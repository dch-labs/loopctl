# loopctl

A Rust framework for building agent loops from composable traits — bring your own model and tools; tuned so smaller local models run agent loops with the discipline.

[![CI](https://github.com/dch-labs/loopctl/actions/workflows/ci.yml/badge.svg)](https://github.com/dch-labs/loopctl/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/loopctl.svg)](https://crates.io/crates/loopctl)
[![docs.rs](https://docs.rs/loopctl/badge.svg)](https://docs.rs/loopctl)
[![license](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](LICENSE)

**Guide:** <https://loopctl.rs>

## Overview

`loopctl` provides the core infrastructure for building LLM-based agent loops: a streaming
API client abstraction, tool registry, loop detection and convergence, fallback model chains,
cancellation, and a default loop engine (`BareLoop`). You bring your own LLM provider client
and tool implementations; the framework handles the rest.

## Why loopctl

Any model can drive the loop — the difference is what happens when the model is
smaller than frontier grade. A frontier model holds its agent discipline in its
weights: it emits valid tool calls, stays on goal, checks its own work. A smaller
model fails at those in predictable ways, so loopctl moves that discipline into
enforced loop structure, so that local model running on Ollama, vLLM, or llama.cpp 
runs an agent loop that stays on task (`FrontierProfile` is the opt-out for models that don't need the help):

- **Constrained tool calls** — tool schemas compile to provider grammars (vLLM guided
  decoding), so a malformed call cannot be emitted, only a valid one.
- **Verify-on-write** — write-class tool calls trigger a pluggable verifier, and the
  errors feed the next turn instead of shipping silently.
- **Tool-call memoization** — repeat calls return cached output instead of re-running
  and polluting the context.
- **Context re-injection** — the goal and plan are re-emitted at every turn boundary,
  so a smaller model does not drift off-task after ten turns.
- **Aggressive compaction** — context is kept tight, because a smaller model's
  effective reasoning degrades faster than a frontier model's as the window fills.

A framework in genre, a library in shape — loopctl never owns your main loop. The
surface is traits (`Tool`, `ApiClient`, observers); the engine is one more component
you take or leave, down to driving its sans-IO state machine (`LoopMachine`) yourself,
with a serializable, resumable run state, no panics anywhere in non-test code
(clippy-denied), and `default = []` — no optional dependencies until you opt into each one.

## Modules

| Module | Description |
|--------|-------------|
| [`api`](https://docs.rs/loopctl/latest/loopctl/api/index.html) | `ApiClient` trait for LLM provider communication (streaming + non-streaming) |
| [`api::error`](https://docs.rs/loopctl/latest/loopctl/api/error/index.html) | API error types with retry classification |
| [`ask`](https://docs.rs/loopctl/latest/loopctl/ask/index.html) | External approval for `ask` decisions — the parked-ask channel: an `AskResolver` receives each `PendingAsk` and answers `Approve` or `Deny`; `ApprovalChannel` and `SyncAskResolver` ship |
| [`attachment`](https://docs.rs/loopctl/latest/loopctl/attachment/index.html) | Compaction-immune attachments — data the agent pins so what it renders survives any compactor: `AttachmentStore` renders `FileAttachment`, `MemoryAttachment`, `DocumentAttachment`, and `TodoAttachment` into one consolidated user message that rides every outbound request as per-turn transient context; `FileAttachment::inline` truncates contents past 8 KiB by default, and its `truncate` flag turns that off; a `DocumentAttachment` rides as a `MessagePart::Document` under a 20 MiB cap |
| [`budget`](https://docs.rs/loopctl/latest/loopctl/budget/index.html) | The budget gate — spend accumulation with soft and hard lines: `BudgetGate` counts the turn-serving usage a run reports along four `BudgetDimension`s (tokens, turns, wall-clock, US dollars) — compaction-pass model calls add no tokens or dollars, but their elapsed time counts toward the wall-clock lines and can refuse the next turn's model request — warns once per soft crossing, and refuses the next turn's model request at a hard one |
| [`cancel`](https://docs.rs/loopctl/latest/loopctl/cancel/index.html) | Cooperative cancellation via `CancelSignal` — a one-shot `tokio_util::sync::CancellationToken` wrapper (re-armed with `reset()`; avoids the `AtomicBool` + `Notify` TOCTOU race) |
| [`capabilities`](https://docs.rs/loopctl/latest/loopctl/capabilities/index.html) | Capability traits (`Observable`, `Detectable`, `Compactable`, etc.) |
| [`compact`](https://docs.rs/loopctl/latest/loopctl/compact/index.html) | Context compaction: `ContextCompactor` trait, `TruncatingCompactor`, `TokenSplitter` |
| [`config`](https://docs.rs/loopctl/latest/loopctl/config/index.html) | Session configuration (`LoopConfig`) |
| [`contributor`](https://docs.rs/loopctl/latest/loopctl/contributor/index.html) | `ContextContributor` — turn-boundary context injection (re-emit goals and plans so smaller models don't drift) |
| [`detection`](https://docs.rs/loopctl/latest/loopctl/detection/index.html) | Loop detection, convergence detection, `DetectionManager` |
| [`determinism`](https://docs.rs/loopctl/latest/loopctl/determinism/index.html) | Injectable clock, id, and randomness seams for deterministic replay — the `Clock`, `IdGen`, and `Rng` traits the engine reads instead of the system sources; pinned, a run's ids, timestamps, and jitter replay exactly when the host controls the other inputs too (cassette replay), while the defaults use live time and randomness |
| [`engine`](https://docs.rs/loopctl/latest/loopctl/engine/index.html) | `BareLoop<C>` — the default agent loop engine (stream → accumulate → dispatch tools → repeat) |
| [`error`](https://docs.rs/loopctl/latest/loopctl/error/index.html) | Central `LoopError` enum for all framework operations |
| [`fallback`](https://docs.rs/loopctl/latest/loopctl/fallback/index.html) | Circuit-breaker pattern for automatic API model fallback (`FallbackManager`) |
| [`loaders`](https://docs.rs/loopctl/latest/loopctl/loaders/index.html) | Document loaders: `Loader`, `TextLoader`, `LoadedDocument`, `PageText`, `require_text` — bytes in, pages of text out, blank pages counted rather than hidden; the `pdf` feature adds `loaders::pdf::PdfLoader` |
| [`memory`](https://docs.rs/loopctl/latest/loopctl/memory/index.html) | `LoopMemory` trait and entry types; `memory::builtin` provides `InMemoryStore`; `memory::search_tool` provides `SearchMemoriesTool` — a read-only `Tool` the model itself calls (`search_memories`) to query any `LoopMemory` store mid-turn, the active complement to the engine's bounded per-turn retrieval, rendering results under the same provenance framing as the passive path and excluding `provider-derived` entries unless opted in; `memory::trajectory` captures runs as `TrajectoryRecord`s (JSONL or in-memory) via `TrajectoryObserver`; `memory::consolidate` decays, clusters, merges, and prunes entries (`consolidate_entries`); `memory::extractor` mines learned memories from recorded trajectories (`extract`, `ExtractionObserver`) |
| [`message`](https://docs.rs/loopctl/latest/loopctl/message/index.html) | Conversation types: `Message`, `MessagePart`, `ToolContent`, roles |
| [`metrics`](https://docs.rs/loopctl/latest/loopctl/metrics/index.html) | Per-run metrics behind the `metrics` feature: `AgentMetrics` snapshots (turn counts, `LatencyHistogram` percentiles, per-tool `ToolStats`, `TokenTotals` with cache/reasoning detail), the `MetricsObserver` that fills them from engine callbacks, the metric registry catalog (`registry::all`/`lookup`/`validate` — every signal declared under the telemetry contract, with kind and closed label set; every declared row has an emission site, enforced by a build gate), and `MetricsLayer` — a `tracing` layer that stores the crate's own telemetry events into the validated registry store; `tracing_spans` additionally records runs, turns, and tool calls as `OTel` GenAI-shaped spans; the workspace companion `loopctl-otel` exports the whole surface (spans, `AgentMetrics` rollups, registry snapshots), while `loopctl-langfuse` exports spans and `AgentMetrics` scores in Langfuse's native model |
| [`middleware`](https://docs.rs/loopctl/latest/loopctl/middleware/index.html) | Tool dispatch pipeline: timeouts, permissions, output limits, unknown-tool handling |
| [`observer`](https://docs.rs/loopctl/latest/loopctl/observer/index.html) | `LoopObserver` trait and `ObserverHost` for lifecycle event observation |
| [`presets`](https://docs.rs/loopctl/latest/loopctl/presets/index.html) | Small-model runtime profiles: `ConstrainedProfile`, `FrontierProfile`, `GoalReminder` |
| [`pricing`](https://docs.rs/loopctl/latest/loopctl/pricing/index.html) | Price tables and cost math — estimated spend from reported usage: `PriceTable` (a vendored, dated table of per-model `ModelPrice` rows, with override files that replace or add rows without a release) and the math that turns a `Usage` report into a `CostBreakdown`; an estimate for budgeting, not an invoice |
| [`reflection`](https://docs.rs/loopctl/latest/loopctl/reflection/index.html) | Failure reflection and recovery strategies (`Reflector`, `RecoveryStrategy`) |
| [`managers`](https://docs.rs/loopctl/latest/loopctl/managers/index.html) | `LoopManagers` — the default infrastructure bundle |
| [`stream`](https://docs.rs/loopctl/latest/loopctl/stream/index.html) | Streaming event types, accumulator, stop reasons, usage tracking; `stream::repetition` is the repetition guard — an armed-by-default detector that aborts a degenerate generation loop (one byte window repeated verbatim, four consecutive times by default; a run of one character — a box-drawing border, a rule of dashes — is a line, not a loop, and aborts only as a runaway at a 4 KiB line) with a typed error instead of decoding it to the provider's output cap, on streaming and non-streaming turns alike; configurable and disarmable through `StreamHandler::with_repetition_guard` or `LoopManagers::with_repetition_guard` |
| [`structured`](https://docs.rs/loopctl/latest/loopctl/structured/index.html) | Structured output: `request_structured` (native `response_format`), `request_structured_prompted` (schema-in-prompt fallback), `StructuredOutput` trait, `ToolConstraint` |
| [`tool`](https://docs.rs/loopctl/latest/loopctl/tool/index.html) | `Tool` trait, `ToolRegistry`, `ToolSchema`, `ToolOutput`, `FnTool` adapter; `tool::provider::ProviderToolDefinition` names a provider-native tool |
| [`tracing_spans`](https://docs.rs/loopctl/latest/loopctl/tracing_spans/index.html) | Engine span hierarchy — `agent.run` / `agent.turn` / `agent.tool` emitted as DEBUG spans on target `loopctl::engine`, wire-facing fields carrying their final OTel GenAI names from emission, so one run renders as a trace tree in any `tracing` collector or OTLP backend |
| [`transport`](https://docs.rs/loopctl/latest/loopctl/transport/index.html) | The HTTP transport seam — `HttpTransport`, the trait every provider client sends through whatever carries the bytes (object-safe, so a client holds it as `Arc<dyn HttpTransport>`), and the data it exchanges: `TransportRequest` (`post_json` serializes the body once and applies `content-type: application/json`; `get` carries no body; `deadline` is a per-request total timeout the carrier enforces on top of its own settings — for a bounded exchange, not a streamed generation, which the stream handler budgets), `TransportResponse` (status, headers, and a `BodyStream` of byte chunks), and `Header` — string-typed, with `Header::sensitive` marking a credential whose value never prints through `Debug` |
| [`cassette`](https://docs.rs/loopctl/latest/loopctl/cassette/index.html) | The provider record/replay engine — `CassetteFile` (the format; every committed fixture parses), `scrub`/`scan_for_secrets` (credential headers dropped by name or by the host's `sensitive` mark, sensitive query values kept out of a file; the credential shapes the scanner knows refused), `ReplayIndex` (body-byte and contract-header matching), `Recorder` (atomic writes, secrets refused), `ReplayTransport`/`RecordingTransport` (compose record or replay onto any client), `Cassette::from_env`. *Requires `cassette` feature.* |
| [`hooks`](https://docs.rs/loopctl/latest/loopctl/hooks/index.html) | Bidirectional lifecycle control (allow/block/ask before tool use). *Requires `hooks` feature.* |
| [`manifest`](https://docs.rs/loopctl/latest/loopctl/manifest/index.html) | The v1 `loop.yaml` manifest model — strict serde types for every section, named profile overlays with documented merge semantics, compose-style environment interpolation, span-bearing validation errors, and the JSON Schema export that keeps editor tooling in sync with the parser. *Requires `manifest` feature.* |
| [`mcp`](https://docs.rs/loopctl/latest/loopctl/mcp/index.html) | MCP client + server adapters — `McpToolProvider` connects to a Model Context Protocol server and wraps each of its tools as an ordinary `Tool`; `McpServerAdapter` serves a `ToolRegistry` over MCP/stdio to any MCP client. *Requires `mcp` feature.* |
| [`provider`](https://docs.rs/loopctl/latest/loopctl/provider/index.html) | LLM provider clients and dialect constructors — `OpenAiClient`, `AnthropicClient`, `GeminiClient`, and `BedrockClient`, each behind its own feature, with `embeddings` (the Ollama and OpenAI embedders), `transport` (`ReqwestTransport`, the reqwest carrier every client uses until a host installs its own with `with_transport`), and `wire` (the host tap) beside them; a dialect vendor (`ollama`, `zai`, `deepseek`, …) gets a configured shared wire through its `*_builder` constructor rather than a client of its own. *Requires `providers`; each provider its own flag.* |
| [`testing`](https://docs.rs/loopctl/latest/loopctl/testing/index.html) | Mock API client, mock tools, and test fixture factories. *Requires `testing` feature.* |

## Quick Start

### Run an Agent on Your Local Ollama

No API key required — just a local [Ollama](https://ollama.com) with any tool-calling model pulled:

```sh
ollama pull qwen3.8:27b
cargo run --example local-quickstart --features ollama
```

The example ([`examples/local-quickstart.rs`](examples/local-quickstart.rs)) registers one
tool, points `BareLoop` at your local model, and prints the model's final answer — the
whole loop in about seventy lines.

### Implement a Tool

```rust,no_run
use loopctl::tool::{Tool, ToolContext, ToolOutput, ToolError, ToolSchema};
use serde_json::{Value, json};
use std::pin::Pin;
use std::future::Future;

struct EchoTool;

impl Tool for EchoTool {
    fn name(&self) -> &str { "echo" }
    fn description(&self) -> &str { "Echoes back the input" }

    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "echo",
            "Echoes back the input",
            json!({
                "type": "object",
                "properties": { "message": { "type": "string" } },
                "required": ["message"]
            }),
        )
    }

    fn call(&self, input: Value, _ctx: &ToolContext)
        -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + '_>>
    {
        let msg = input["message"].as_str().unwrap_or("").to_string();
        Box::pin(async move { Ok(ToolOutput::text(msg)) })
    }
}
```

### Provider-native tools

Every tool above is client-side: the model asks, the loop runs it, the result goes back.
A *provider-native* tool is the other arrangement — the provider's own web search or code
execution, run on its infrastructure inside one request, which is how a small model that
cannot hold a multi-step tool loop still gets a lookup done. Name one in the provider's
own vocabulary and hand it to the request:

```rust,no_run
use loopctl::structured::RequestOptions;
use loopctl::tool::provider::ProviderToolDefinition;

let search = ProviderToolDefinition::new("web_search_20250305")
    .with_name("web_search")
    .with_config(serde_json::json!({ "max_uses": 3 }));
let options = RequestOptions::default().with_provider_tools(vec![search]);
```

The definitions ride every turn's request options (`RequestOptions::provider_tools`,
`with_provider_tools`); `BareLoop::set_provider_tools` / `with_provider_tools` set them
once for every turn. **The honesty rule:** whether they reach the wire is the client's
to say — `ApiClient::supports_provider_tools()` — and a client that cannot forward them
refuses the turn with a configuration error naming `provider_tools` rather than dropping
them, because a tool the host asked for that never reached the model is indistinguishable
from a model that ignored it. The OpenAI, Anthropic and Gemini clients forward them, each
spelling the kinds its wire carries — Anthropic any server tool (`web_search_20250305`,
`code_execution_20250522`: a `name` where the API wants one, an object `config` flattened
into the tool entry), Gemini `google_search`, the OpenAI chat wire `web_search` — and
refusing every other kind by name before the request leaves; Bedrock refuses the request.
The testing mock opts in with `MockApiClient::with_provider_tool_support`.

What the provider's tool did comes back in the turn as `MessagePart::ProviderEvent { provider,
kind, data }` parts — Anthropic's `server_tool_use` and `web_search_tool_result` blocks,
Gemini's `groundingMetadata`, OpenAI's `url_citation` annotations — each carried verbatim
and never dispatched: the loop completes the turn on its text with nothing to run. Anthropic
replays its own events on the next turn, as its API requires of server-tool blocks; the
other wires, and every wire for another provider's event, drop them at request-build time,
so the part stays in the history for the host to read with `MessagePart::as_provider_event`.

### Run an Agent Loop

```rust,no_run
use loopctl::engine::BareLoop;
use loopctl::engine::core::Loop;
use loopctl::engine::RunConfig;
use loopctl::provider;
use loopctl::tool::ToolRegistry;
use loopctl::config::SessionConfig;
use std::sync::Arc;

// A client for a local Ollama model (localhost:11434 by default); no API key, needs the "ollama" feature.
let client = Arc::new(provider::ollama("qwen3.8:27b")?);

// Register tools (any `Tool` impl — see "Implement a Tool" above).
let registry = ToolRegistry::new();
registry.register(EchoTool);

// Configure
let config = SessionConfig::default();

// Run
let mut agent = BareLoop::new(client, registry, config);
let result = agent
    .run("Use the echo tool to say hello", &RunConfig::default())
    .await?;
println!("Completed in {} turns", result.turn_count());
```

### Use the Testing Module

```toml
[dev-dependencies]
loopctl = { version = "0.7", features = ["testing"] }
```

```rust,no_run
use loopctl::testing::{MockApiClient, MockTool, test_config};
use loopctl::engine::BareLoop;
use loopctl::engine::RunConfig;
use loopctl::engine::core::Loop;
use loopctl::tool::ToolRegistry;
use std::sync::Arc;

let mut client = MockApiClient::new("test-model");
client = client.with_text_response("Hello from the mock");

let mut registry = ToolRegistry::new();
registry.register(MockTool::new("demo", "A demo tool"));

let mut agent = BareLoop::new(
    Arc::new(client),
    registry,
    test_config(),
);
// let result = agent.run("test input", &RunConfig::default()).await;
// assert!(result.is_ok());
```

### Record and replay

The `cassette` feature turns any provider client's transport into a cassette: a YAML file of scrubbed exchanges, matched on request bytes. Replay answers from the file and fails a request that was not recorded, by name — so a suite runs offline against what a provider once accepted, and a client refactor that drifts a byte stops the run. Replay matches a request's body byte for byte and requires every recorded query pair with its value, but tolerates pairs the request adds — a new query option alone does not cause a miss, so assert on the request itself when that matters.

Recording wraps the carrier the client already uses and writes the cassette when the transport is dropped — a relative path is resolved against the working directory when the transport is built; a write the drop cannot complete — a refusal, a failure, or a capture that refused an exchange — is announced on stderr and removes whatever cassette was at the path when it can, it is a regular file, and it reads as a cassette — never one the host published to that same path through the handle, while a backup it published elsewhere shields nothing, and never a file that is no cassette — saying which — best effort, since a removal that fails while stderr also refuses the notice leaves it in place unsaid, so a host that must be certain writes through `Recorder::write` and checks the result; a stale one is then never silently replayed as the new run's; a host that must know publication succeeded builds with `new` and writes itself. The recorder keeps every completed exchange in memory until the transport is dropped — the tee copies each response chunk as the caller polls it — so a long session or a large response costs host memory before publication: `RecordingTransport::with_max_response_bytes` bounds one response (a capture that passes it is refused whole, the live response untouched), `Cassette::from_env_with` passes the same cap to the recorder the environment switch builds, and nothing bounds a session as a whole, so record long ones in shorter pieces.

The scrub keeps credentials out of a file where it can: a request header that carries one is dropped by its name or by the host's own `Header::sensitive` mark, sensitive query values (`key`, `api_key`, `apikey`, `token`, `access_token`, `sig`, matched after one round of percent-decoding, with tabs and newlines ignored as a URL parser ignores them) are replaced by the replay dummy, a marked response header is dropped the same way, and `scan_for_secrets` refuses a file carrying the credential shapes it knows. A secret it does not recognize is kept — a token of an unknown shape, a secret inside a request or response body, a value under a name escaped more than once, or a credential in a **path segment** (`/v1/files/<token>`), which is recorded verbatim as the route and spelled in full in every miss message, since the route is what a replay matches on — so review a cassette's bodies, query values, and paths before sharing one, and keep credentials out of paths at the provider's end. A miss message names the request's method, path, and query names and elides every query value, so nothing under a query name reaches a host's log — but the path reaches it whole.

A capture that speaks to several hosts on one path records each exchange's origin beside its path and replays each host its own response; a route with one host replays wherever the cassette is replayed — portable by design, so replay on its own never catches a client pointed at the wrong base URL; a host that relied on that asserts the destination itself, or turns on `require_origin_match` on the replay transport or in `CassetteOptions`, which holds every recorded origin to the request's host — and a cassette written before origins were recorded — or a fixture that leaves them out — matches on path alone, so split a multi-host capture by destination when writing one by hand. One recording session owns a path at a time: a session that still holds a send or a body publishes when the last of them is gone, so settle it before another session records to the same file, or give each session its own path.

```toml
[dependencies]
loopctl = { version = "0.7", features = ["cassette", "openai"] }
reqwest = "0.13"
futures = "0.3"
```

```rust,no_run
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
```

Every committed cassette under `tests/cassettes/` parses with `CassetteFile::read`. The replay example reads `tests/cassettes/openai/minimal_text.yaml` relative to the crate it runs from — copy the cassette out of this repository into yours first; the recording example writes its own `my_scenario.yaml` beside it, and `record_live` never reads that path back, so the two never collide.

### Structured Output

Two paths, one decision: **native** enforcement where the provider supports it,
**prompted** fallback where it doesn't (most local models behind Ollama/vLLM
reject or ignore `response_format`, and loopctl since 0.3.0 rejects request
options a client cannot forward rather than degrading silently).

```rust,no_run
use serde::Deserialize;

use loopctl::api::ApiClient;
use loopctl::message::Message;
use loopctl::structured::{StructuredOutput, request_structured, request_structured_prompted};

// The type the model must fill in — the schema below is the contract.
#[derive(Deserialize)]
struct RouteDecision {
    route: String,
    confidence: f64,
}

impl StructuredOutput for RouteDecision {
    fn name() -> &'static str { "route_decision" }
    fn schema() -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "route": {"type": "string"},
                "confidence": {"type": "number"}
            },
            "required": ["route", "confidence"],
            "additionalProperties": false
        })
    }
}

async fn demo(
    client: &dyn ApiClient,
    messages: Vec<Message>,
) -> Result<(), loopctl::structured::StructuredError> {
    // Native path — the provider enforces the schema (OpenAI strict mode, Anthropic forced tool):
    let _decision: RouteDecision = request_structured(client, messages.clone(), None).await?;

    // Prompted path — the schema rides the system prompt; the output is
    // parsed leniently; one corrective retry is made on failure. Works on
    // providers that reject or ignore `response_format`.
    let _decision: RouteDecision = request_structured_prompted(client, messages, None).await?;
    Ok(())
}
```

### Pause and resume

A cancelled run is terminal; a *paused* one is not. Ask the loop to stop cleanly at its next
step boundary and continue later:

```rust,no_run
use loopctl::budget::{BudgetGate, BudgetLimits};
use loopctl::engine::BareLoop;
use loopctl::engine::core::Loop;
# use loopctl::testing::MockApiClient;
# use loopctl::tool::ToolRegistry;
# use loopctl::config::SessionConfig;
# use loopctl::managers::LoopManagers;
# let client = std::sync::Arc::new(MockApiClient::new("test-model"));
# let registry = ToolRegistry::new();
# let config = SessionConfig::default();
let mut agent = BareLoop::new(std::sync::Arc::clone(&client), registry, config)
    .with_budget_gate(BudgetGate::new(BudgetLimits::default()));
let signal = agent.pause_signal();
// From another task, before or while the run is going:
signal.pause();
let run = agent.run("work", &Default::default()).await?;
// run.stop_reason is None and run.paused_at is Some(0): the run parked at its
// first step boundary, before any model call, and returned cleanly.
let checkpoint = agent.checkpoint().expect("parked between steps");
// Later, possibly in another process after serializing the checkpoint. The
// checkpoint carries the gate's tallies, never the gate or its policy — attach
// one again before the first run, and the tallies are counted into it:
let mut resumed = BareLoop::resume(checkpoint, SessionConfig::default(), client, ToolRegistry::new(), LoopManagers::new())?
    .with_budget_gate(BudgetGate::new(BudgetLimits::default()));
let run = resumed.run("continue", &Default::default()).await?;
```

The step in flight finishes before the pause lands; a model call in progress is cut the way a
cancellation cuts it — its partial deltas are never committed — and the machine parks with the
step the pause pre-empted (`MachineState::Paused`). `checkpoint()` hands back everything a fresh
construction would zero — the machine and its history, the run record, the usage anchor and
estimate calibration, the budget gate's tallies, steering not yet drained — and is `None` while a
run is in flight, once the machine has reached a terminal state, or on a loop with no run record
to carry (a loop resumed but not yet run hands back the checkpoint it was resumed from). `resume`
un-parks the machine to that step and restores all of it; the run you start on the resumed loop is
a new run over the committed history, so the model's first resumed call sees what the pre-empted
one would have, plus the new input — and tool calls the pause left owed are dispatched and answered
before that input is taken, unless a pause is already pending when that run starts, in which case
the owed step is parked again with its calls unanswered. Whatever the checkpoint's machine holds
pending — the results of a phase completed while it was parked, or a message staged on it — is
committed before that input too. The checkpoint carries the gate's
tallies, never the gate or its policy: attach a gate again with `with_budget_gate(..)` before
the first `run()`, and the tallies are counted into it the moment it is attached — without one the
resumed run is unbudgeted. The wall-clock line is the exception: measured from each run's own
start, it begins afresh. The loop takes configuration until that first run. A managers bundle that
is default by `LoopManagers::is_default` — no pipeline, observers or memory — gets the default
profile (the goal reminder and middleware); one that is not keeps its shape, and a custom clock or
context manager alone still counts as default, so it receives them too. Hooks see
`RunEndReason::Paused` and observers get `RunEndContext::paused_at` — unless a cancellation
arrives after the loop parks and before the run-end hook runs, which reads
`RunEndReason::Cancelled`, since cancellation is checked first — including while finalization
awaits memory consolidation. A paused run is not offered a follow-up turn, and `run()` on a parked
loop is refused (`LoopError::InvalidInput`) — resume it from a checkpoint. A run dropped while the
resumed loop is settling its owed calls leaves that loop refused the same way, and its `checkpoint()`
is `None` too: the way on is the checkpoint it was resumed from, which still carries the owed calls,
so the next run dispatches them again — reconcile whatever the abandoned run's tools completed, or
let only idempotent tools settle that step, before resuming from it.

## Feature Flags

| Feature | Default | Depends on | Description |
|---------|---------|------------|-------------|
| `derive` | No | — | Re-exports `loopctl-derive`: `#[derive(Tool)]` generates the `Tool` impl (name, description, schema, dispatch) from a `Deserialize` input struct |
| `azure` | No | `providers`, `openai` | Azure OpenAI via the v1 API — an `OpenAiClient` profile (`AZURE_OPENAI_API_KEY`, resource-named endpoint) |
| `moonshot` | No | `providers`, `openai` | Moonshot AI (Kimi) — an `OpenAiClient` profile (`MOONSHOT_API_KEY`, `api.moonshot.ai`) |
| `bedrock` | No | `providers`, `streaming`, `anthropic`, `hmac`, `sha2`, `hex` | AWS Bedrock (`BedrockClient`) — SigV4 auth, Anthropic-native + Converse paths, binary event-stream decoding |
| `hooks` | No | — | Bidirectional lifecycle hooks (allow/block/ask before tool use, compaction) |
| `wire-tap` | No | `providers` | A host-installed tap on every provider exchange (`provider::wire::WireTap`, installed with `with_wire_tap` on the six client builders): each request's head and body bytes as sent (the headers the client itself applied — transport defaults such as `User-Agent` ride the request but are not reported), the response's head, every streamed frame as it arrived, and one summary at the end — credential headers and key-like query values redacted by name, bodies passed as received for the host's own retention policy |
| `cassette` | No | `serde_yaml_ng` | The provider record/replay engine (`loopctl::cassette`): the cassette format every committed fixture parses with (`CassetteFile`), the scrubber that keeps credential headers — by name or by the host's `sensitive` mark — and sensitive query values out of a file, and refuses the credential shapes the scanner knows (`scrub`, `scan_for_secrets`), the replay index that matches body bytes and contract-header presence (`ReplayIndex`), a recorder that writes atomically and refuses a file carrying a secret (`Recorder`), and the two transports a host composes onto any client with `with_transport` — `ReplayTransport`, which fails an unrecorded request by name, and `RecordingTransport`, which wraps the client's own carrier; `Cassette::from_env` picks one from `LOOPCTL_CASSETTE` |
| `testing` | No | — | Mock clients, tools, and test fixtures |
| `tool_health` | No | — | Per-tool health monitoring, circuit breakers, and self-healing routing |
| `tool_shield` | No | `tool_health` | `ToolSafetyShield` risk evaluation (`UnixShield` reference patterns) + opt-in `SafetyShieldMiddleware` enforcement of Block decisions |
| `builtin_tools` | No | `base64` | Built-in tools under `tool::builtin`: `ThinkTool` (a no-side-effect scratchpad the model reasons into before acting) and `ReadTool` (line-aware reading over a pluggable `ContentSource`: `cat -n` numbering, truncation markers that name the next offset, multipart image reads with an encoded-size ceiling, binary refusal, and a size-probe guard); explicit registration only |
| `search_tools` | No | `builtin_tools`, `ignore`, `lru`, `regex` | The search family under `tool::builtin::search`: `GlobTool`, `GrepTool`, `CodeSearchTool`, and `TreeTool`, each generic over a pluggable `SearchSource` (a `ContentSource` that can also walk, sniff binaries, and bound reads) — `FsSearchSource` ships as the filesystem implementation. Gitignore-aware walking (`.gitignore` inside git work trees, plus the always-applied `.ignore`-style custom names `.loopctlignore`/`.dchignore` and an always-exclude list for `target/`, `node_modules/`, and friends), a process-global LRU regex cache shared by the content searches, and large-output shaping that spills oversized results to a file under the context's temp directory with a preview and a Read-tool pointer; a GitHub-tree source can serve the same four tools unchanged |
| `shell_tools` | No | `builtin_tools`, `libc`, `tokio/process`, `tokio/io-util` | Command execution over a pluggable `ShellBackend`: the `Shell` tool (neutral name so gate policies stay OS-portable — `command`/`timeout_s`/`background`, dual-stream capture under a one-million-byte per-stream cap, timeout with process-group kill, a dynamic-concurrency allowlist for read-only commands) plus the `Jobs` tool over a shared host-created `JobStore` (list/poll/cleanup of background jobs); `UnixShellBackend` (`bash -c`, pgkill) ships `#[cfg(unix)]`, a second backend serves the same schema unchanged, and platforms without a backend answer an honest refusal. Ships off by default — no preset registers it |
| `fs_tools` | No | `builtin_tools`, `libc`, `tempfile`, `tokio/fs`, `tokio/io-util` | Filesystem family under `tool::builtin::fs`: `WriteTool`, `EditTool`, `MultiEditTool`, `FileViewerTool`, and `FileSource` — the filesystem `ContentSource` implementation (a `FileSession`-backed source sharing the read tool's staleness baselines); hosts with their own file trees plug in any `ContentSource` |
| `file_memory` | No | — | `memory::FileMemoryStore` — a `LoopMemory` backend persisting to a JSONL file (one entry per line, atomic rewrites on consolidation), so learned memory survives a process restart with zero extra dependencies |
| `file_grants` | No | — | File-backed `tool::grant::FileGrantStore` — tool grants persisted across process restarts (no new dependencies); the `GrantStore` seam itself is always available |
| `vector_index` | No | — | Vector primitives under `memory::vector`: `EmbeddingProvider` + `VectorIndex` traits, `HashingEmbedder` (deterministic test embedder) and `LinearVectorIndex` (brute-force cosine search) reference impls |
| `vector_memory` | No | `vector_index` | `memory::VectorMemoryStore` — a semantic `LoopMemory` backend: embeds entries through an `EmbeddingProvider`, blends vector similarity with keyword + tag overlap on retrieve, prunes/merges with index eviction on consolidate; the separate `loopctl-hnsw` companion crate supplies an HNSW `VectorIndex` for approximate search at scale, and `loopctl-sqlite`'s `sqlite-vec` feature a durable `SqliteVectorIndex` (exact cosine search inside SQLite, vectors in a `vec0` table — `cargo run -p loopctl-sqlite --features sqlite-vec --example vector_index`); real embedders arrive via the `openai`/`ollama` provider flags (`provider::embeddings`) |
| `streaming` | No | `async-stream` | Streaming engine path: `StreamHandler` (retry, timeout, fallback), per-delta observer callbacks (`on_text_delta`, `on_thinking_delta`), `text_streamer`. Without it the engine drives each turn via `ApiClient::create_message`. |
| `providers` | No | `reqwest`, `httpdate`, `bytes` | Base HTTP provider support; enables the `provider` module |
| `openai` | No | `providers`, `streaming` | OpenAI-compatible API client (`provider::openai`); with `vector_index`, `provider::embeddings::OpenAiEmbedder` — the `/v1/embeddings` `EmbeddingProvider` (`text-embedding-3-small`, Matryoshka truncation, batch splitting, index-keyed reassembly) |
| `anthropic` | No | `providers`, `streaming` | Anthropic Claude API client (`provider::anthropic`) |
| `ollama` | No | `providers`, `openai` | Ollama local model client (OpenAI-compatible); with `vector_index`, `provider::embeddings::OllamaEmbedder` — the native `/api/embed` `EmbeddingProvider` (`nomic-embed-text`, local and key-free) |
| `self_hosted` | No | `providers`, `openai` | Self-hosted OpenAI-compatible server preset (`provider::self_hosted_builder`) — llama.cpp default endpoint (`SELF_HOSTED_BASE_URL` overrides), no API key required (placeholder always sent — the preset never reads `OPENAI_API_KEY`; pass `with_api_key` for a checking gateway), usage-chunk off; serves llama.cpp, vLLM, LM Studio, NVIDIA NIM, and any OpenAI-wire endpoint |
| `deepseek` | No | `providers`, `openai` | DeepSeek API client (OpenAI-compatible) |
| `grok` | No | `providers`, `openai` | Grok (xAI) API client (OpenAI-compatible) |
| `xai` | No | `grok` | Alias for `grok` (xAI API client) |
| `gemini` | No | `providers`, `streaming` | Google Gemini API client (`provider::gemini`) |
| `zai` | No | `providers`, `anthropic` | Z.AI API client (Anthropic-compatible) |
| `grammar` | No | `providers` | Tool-call grammar providers for grammar-aware samplers (vLLM `guided_json`); enables the `Grammar` mode of `ToolConstraint` |
| `schema_validation` | No | `jsonschema` | JSON Schema validation of `Correction::modified_input` in `LlmReflector` (pulls `jsonschema`); when off, validation is skipped |
| `redaction` | No | `regex` (+ `unicode-case`, `unicode-perl`) | `RedactingMiddleware` — scrub secrets (bearer headers, AWS keys, PEM blocks, PATs, high-entropy tokens) from tool output as `[REDACTED:<kind>]`; the curated literals need a Unicode-capable `regex`, so the feature scopes exactly those two `regex` features |
| `mcp` | No | `rmcp`, `streaming`, `reqwest`, `jsonschema` | MCP client + server adapters — adapt foreign MCP servers' tools as `Tool` impls (`McpToolProvider`), or serve a `ToolRegistry` over MCP/stdio to any MCP client (`McpServerAdapter`; served schemas are validated with `jsonschema`, external refs refused) |
| `manifest` | No | `serde_yaml_ng`, `schemars` | The v1 `loop.yaml` manifest model: `manifest::ManifestDocument` parsing, interpolation, merge, and validation through `ResolvedManifest` |
| `pdf` | No | `lopdf`, `base64` | `loaders::pdf::PdfLoader` — page-level PDF text extraction over `lopdf` (page cap, blank pages counted), and `document_part` for the bytes as a `MessagePart::Document`; the `loaders` module itself needs no feature |
| `metrics` | No | `tracing-subscriber` | Run metrics: `metrics::AgentMetrics` per-run snapshot (turn counts, fixed-bucket latency percentiles, per-tool stats, token totals with cache/reasoning detail; serde round-trip) filled by `MetricsObserver`, `metrics::registry` — the static catalog of every metric name declared under the telemetry contract, with kind and closed label set, validated through `registry::validate`; every declared row has an emission site, and a build gate fails when one loses it — plus `MetricsLayer`, which stores the crate's `DEBUG` metric events into that validated store, and the `loopctl-otel`/`loopctl-langfuse` companion crates that export it |

### Streaming vs non-streaming

The engine selects a turn mode at runtime via
[`TurnMode`](https://docs.rs/loopctl/latest/loopctl/engine/enum.TurnMode.html)
(`NonStreaming` or `Streaming`), set with
[`set_turn_mode`](https://docs.rs/loopctl/latest/loopctl/engine/struct.BareLoop.html#method.set_turn_mode).
The two modes are independent of *whether* the `streaming` feature is compiled
in, though the feature gates what `Streaming` can do:

- [`TurnMode::NonStreaming`](https://docs.rs/loopctl/latest/loopctl/engine/enum.TurnMode.html#variant.NonStreaming)
  drives each turn via [`ApiClient::create_message`] — a single request/response
  with no per-delta callbacks. The full assistant text surfaces through
  [`on_response`](https://docs.rs/loopctl/latest/loopctl/observer/trait.LoopObserver.html#method.on_response).
  Always available, even under `default = []`.

- [`TurnMode::Streaming`](https://docs.rs/loopctl/latest/loopctl/engine/enum.TurnMode.html#variant.Streaming)
  routes turns through [`StreamHandler`](https://docs.rs/loopctl/latest/loopctl/stream/handler/struct.StreamHandler.html)
  with retry, timeout, rate-limit detection, and `on_text_delta` /
  `on_thinking_delta` callbacks for real-time token display. Requires the
  `streaming` feature (implied by every HTTP provider).

The constructor default is `Streaming` when the `streaming` feature is enabled
and `NonStreaming` otherwise — but a constructed loop can switch to either mode
at runtime regardless of the default.

### Documents

A document reaches a model either as text a loader extracted or as the bytes
themselves in a `MessagePart::Document` part, which the OpenAI, Anthropic and
Gemini wires carry (Bedrock refuses it before the wire with a configuration
error naming the wire); text is the path that works for a model that does not
read documents. `loopctl::loaders` turns bytes
into pages: `TextLoader` reads any UTF-8 text file as one page and needs no
feature, and the `pdf` feature adds `loaders::pdf::PdfLoader`, which reads a PDF
with `lopdf` and reports one `PageText` per page — a blank or image-only page
comes back empty and is counted (`LoadedDocument::empty_pages`), never dropped,
so a scanned file is a signal rather than a silent blank. `require_text` refuses
a document with no text at all, naming the page count and the two ways out (a
model that reads documents natively, or OCR outside loopctl); `into_text`
renders the pages under `--- page N ---` headers, and `into_message_parts`
yields one text part per page that has text. `PdfLoader::document_part`
makes the bytes themselves a document part — after the same read, and under a
byte cap the host names.

```rust
use loopctl::loaders::{Loader, TextLoader, require_text};

let bytes = std::fs::read("notes.md").expect("the file reads");
let document = TextLoader.load(bytes, "notes.md").expect("UTF-8 text loads");
require_text(&document).expect("a text file has text");
let parts = document.into_message_parts();
```

For a model that reads documents natively, `attachment::DocumentAttachment` pins the
bytes themselves: `new(path, bytes, max_bytes)` enforces a byte cap
(`MAX_DOCUMENT_BYTES`, 20 MiB) and renders a `MessagePart::Document` that rides every
request; under the `pdf` feature, `from_bytes` reads the bytes first and refuses a file
that is not a readable, unlocked PDF. `Modality::Document` in a model's stated input
modalities says it reads documents — the curated table lists it for the Claude and
Gemini families — and the engine refuses a request that carries a document for a model
whose stated modalities leave it out, naming the model and pointing at the text path
above; a model with unreported modalities is not refused, and a wire that carries no
document (Bedrock's two paths) refuses the part by name. On the three wires that carry
it the part rides in user messages only, in part order beside the text — as a `file`
part on OpenAI's chat wire, a `document` block on Anthropic's, and `inlineData` on
Gemini's — and a document anywhere else is refused with a configuration error naming
the wire and the role.

## Architecture

At the center is **BareLoop**, the default agent loop. Each turn it requests a
response from an **ApiClient** (your LLM provider) — via the streaming path
(`StreamHandler`) under `TurnMode::Streaming`, or via `create_message` under
`TurnMode::NonStreaming` — then dispatches any requested tool calls through a
**ToolRegistry**. Results are fed back into the conversation and the cycle
repeats until the model ends its turn or a configured limit is reached.

Two cross-cutting concerns run alongside the main loop:

- **Detection & Fallback** — convergence detection, loop detection, and
  automatic model/API fallback when requests fail.
- **ToolRegistry** — holds your registered tools and routes tool calls to them.

## Development

```bash
make ci    # the full gate — the Makefile is the contract; `make -n ci` lists every leg
make test  # tests: default features, all-features, doctests, companion crates
make lint  # auto-format
```

Deliberately outside `ci`, each with its own purpose:

```bash
make conformance   # the provider wire contract, replayed hermetically from cassettes
make doc-census    # doctest census totals: runnable fences and reasoned ignores
make e2e           # live provider gates — needs real credentials, owner-side
make vector-e2e    # live vector-backend gates — needs Qdrant/pgvector reachable
```

The contribution rules live in [CONTRIBUTING.md](CONTRIBUTING.md); the full
contract in [AGENTS.md](AGENTS.md).

## License

Licensed under the terms in [`LICENSE`](LICENSE) — MIT OR Apache-2.0, at your option.
