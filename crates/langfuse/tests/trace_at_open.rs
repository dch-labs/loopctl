//! End-to-end: a run that is still in flight already has its trace.
//!
//! The exporter used to create a run's trace only when the run's span closed,
//! so observations of an open run referenced a trace the server did not hold
//! — invisible on the dashboard for the whole run, and orphaned for good if
//! the process died before the run ended. This binary drives a real engine
//! run into a tool that blocks, drains the queue while the run is open, and
//! asserts on the ingestion batches a Langfuse deployment would receive: the
//! trace exists, carries the session and the model, and precedes the
//! observations that attach to it. Releasing the tool closes the run, and the
//! close updates that same trace with what the run recorded after it opened.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::clone_on_ref_ptr,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::panic,
    clippy::too_many_lines
)]

use std::future::Future;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use loopctl::config::SessionConfig;
use loopctl::engine::{BareLoop, RunConfig, core::Loop};
use loopctl::testing::{MockApiClient, MockResponse, MockToolCall};
use loopctl::tool::{Tool, ToolContext, ToolError, ToolOutput, ToolRegistry, ToolSchema};
use loopctl_langfuse::{LangfuseConfig, install};
use serde_json::Value;
use tokio::sync::Notify;
use tracing_subscriber::Registry;
use tracing_subscriber::layer::SubscriberExt;

/// Captured ingestion events (one JSON value per envelope).
static EVENTS: Mutex<Vec<Value>> = Mutex::new(Vec::new());

fn spawn_mock() -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind on an ephemeral port");
    let port = listener.local_addr().expect("assigned port").port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { break };
            if handle_connection(stream).is_err() {
                break;
            }
        }
    });
    port
}

fn handle_connection(mut stream: TcpStream) -> std::io::Result<()> {
    let mut buf = Vec::new();
    let mut byte = [0_u8; 1];
    while !buf.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte)? == 0 {
            return Ok(());
        }
        buf.push(byte[0]);
    }
    let header_text = String::from_utf8_lossy(&buf).to_string();
    let length: usize = header_text
        .lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(|rest| rest.trim().parse().unwrap_or(0))
        })
        .unwrap_or(0);
    let mut body = vec![0_u8; length];
    stream.read_exact(&mut body)?;
    if let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(&body)
        && let Some(Value::Array(batch)) = payload.get("batch")
    {
        let mut events = EVENTS.lock().unwrap();
        events.extend(batch.iter().cloned());
    }
    let ack = "{\"successes\":[],\"errors\":[]}";
    let response = format!(
        "HTTP/1.1 207 Multi-Status\r\ncontent-type: application/json\r\n\
         connection: close\r\ncontent-length: {}\r\n\r\n{ack}",
        ack.len()
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

/// A tool that answers at once.
struct EchoTool;

impl Tool for EchoTool {
    fn name(&self) -> &'static str {
        "echo"
    }
    fn description(&self) -> &'static str {
        "Echoes a fixed output"
    }
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            self.name().to_string(),
            self.description().to_string(),
            serde_json::json!({"type": "object"}),
        )
    }
    fn call(
        &self,
        _input: serde_json::Value,
        _ctx: &ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + '_>> {
        Box::pin(async { Ok(ToolOutput::text("done")) })
    }
}

/// A tool that reports it has started and then waits to be released.
struct GateTool {
    /// Signalled once the tool is running: the run is open with its first
    /// turn and its first tool already closed.
    entered: Arc<Notify>,

    /// Waited on before the tool answers.
    release: Arc<Notify>,
}

impl Tool for GateTool {
    fn name(&self) -> &'static str {
        "gate"
    }
    fn description(&self) -> &'static str {
        "Blocks until the test releases it"
    }
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            self.name().to_string(),
            self.description().to_string(),
            serde_json::json!({"type": "object"}),
        )
    }
    fn call(
        &self,
        _input: serde_json::Value,
        _ctx: &ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + '_>> {
        let entered = Arc::clone(&self.entered);
        let release = Arc::clone(&self.release);
        Box::pin(async move {
            entered.notify_one();
            release.notified().await;
            Ok(ToolOutput::text("released"))
        })
    }
}

fn tool_call(id: &str, name: &str) -> MockResponse {
    MockResponse {
        text: format!("calling {name}"),
        tool_call: Some(MockToolCall {
            id: id.to_string(),
            name: name.to_string(),
            input: serde_json::json!({}),
        }),
        stop_reason: "tool_use".to_string(),
    }
}

/// An echo turn that completes, a gate turn that blocks, and the terminal
/// reply that closes the run once the gate opens.
fn echo_then_gate_then_terminal() -> Vec<MockResponse> {
    vec![
        tool_call("call_1", "echo"),
        tool_call("call_2", "gate"),
        MockResponse {
            text: "finished".to_string(),
            tool_call: None,
            stop_reason: "end_turn".to_string(),
        },
    ]
}

/// The captured events of the run whose trace carries `session_id`, in
/// capture order: its trace events, and the observations and scores under
/// its trace id. The file's tests run beside each other on one buffer, so
/// each reads only its own run.
fn run_events(session_id: &str) -> Vec<Value> {
    let events = EVENTS.lock().unwrap().clone();
    let is_trace_event = |event: &Value| {
        matches!(
            event["type"].as_str(),
            Some("trace-create" | "trace-update")
        )
    };
    let trace_id = events
        .iter()
        .find(|event| is_trace_event(event) && event["body"]["sessionId"] == session_id)
        .and_then(|event| event["body"]["id"].as_str())
        .map(str::to_string);
    events
        .into_iter()
        .filter(|event| match event["type"].as_str() {
            Some("trace-create" | "trace-update") => event["body"]["sessionId"] == session_id,
            Some("generation-create" | "span-create" | "score-create") => trace_id
                .as_deref()
                .is_some_and(|id| event["body"]["traceId"] == id),
            _ => false,
        })
        .collect()
}

/// The position of `event` in `events`, by identity.
fn position_of(events: &[Value], event: &Value) -> usize {
    events
        .iter()
        .position(|other| std::ptr::eq(other, event))
        .unwrap_or_else(|| panic!("the event belongs to the run: {event}"))
}

#[tokio::test(flavor = "current_thread")]
async fn a_run_in_flight_already_has_its_trace() {
    let port = spawn_mock();
    let (layer, guard) = install(LangfuseConfig {
        host: format!("http://127.0.0.1:{port}"),
        public_key: "pk-test".to_string(),
        secret_key: "sk-test".to_string(),
        batch_size: 100,
    })
    .expect("install");
    let subscriber = Registry::default().with(layer);

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let client =
        Arc::new(MockApiClient::new("test-model").with_responses(echo_then_gate_then_terminal()));
    let registry = ToolRegistry::new();
    registry.register(EchoTool);
    registry.register(GateTool {
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    });
    let mut engine = BareLoop::new(client, registry, SessionConfig::default());
    let session_id = engine.session().id.to_string();

    let subscriber_guard = tracing::subscriber::set_default(subscriber);
    let probe_session = session_id.clone();
    let run_config = RunConfig::default();
    let (result, ()) = tokio::join!(engine.run("hold the door", &run_config), async {
        entered.notified().await;
        let drained = guard.flush(Duration::from_secs(5)).await;
        assert!(drained, "the queue drains while the run is in flight");
        let events = run_events(&probe_session);
        let types: Vec<&str> = events.iter().filter_map(|e| e["type"].as_str()).collect();
        let trace = events
            .iter()
            .find(|e| e["type"] == "trace-create")
            .unwrap_or_else(|| panic!("the in-flight run's trace already exists; got {types:?}"));
        assert_eq!(
            types.first(),
            Some(&"trace-create"),
            "the trace is the first event of its run, ahead of everything under it"
        );
        assert_eq!(trace["body"]["name"], "agent.run");
        assert_eq!(
            trace["body"]["sessionId"], probe_session,
            "the session groups the run from the moment it opens"
        );
        assert_eq!(
            trace["body"]["metadata"]["model"], "test-model",
            "the model the run opened with rides the trace"
        );
        assert_eq!(trace["body"]["tags"][0], "loopctl");
        assert!(
            trace["body"]["level"].is_null(),
            "nothing has failed while the run is open"
        );
        let turn = events
            .iter()
            .find(|e| e["type"] == "generation-create")
            .unwrap_or_else(|| panic!("the first turn closed before the gate: {types:?}"));
        assert_eq!(
            turn["body"]["traceId"], trace["body"]["id"],
            "an observation of an open run attaches to a trace the server already holds"
        );
        assert!(
            position_of(&events, trace) < position_of(&events, turn),
            "the trace is queued before the observations of it"
        );
        assert!(
            !types.contains(&"trace-update"),
            "nothing updates the trace until the run closes: {types:?}"
        );
        release.notify_one();
    });
    assert!(
        result.is_ok(),
        "the run completes once the gate opens: {result:?}"
    );
    drop(subscriber_guard);

    let drained = guard.flush(Duration::from_secs(5)).await;
    assert!(
        drained,
        "every queued envelope ships before the drain returns"
    );
    let events = run_events(&session_id);
    let created = events
        .iter()
        .find(|e| e["type"] == "trace-create")
        .expect("the trace created at open");
    let trace_id = created["body"]["id"].as_str().expect("trace id");
    let updates: Vec<&Value> = events
        .iter()
        .filter(|e| e["type"] == "trace-update" && e["body"]["id"] == trace_id)
        .collect();
    assert_eq!(
        updates.len(),
        1,
        "the run's close updates the trace it opened"
    );
    let update = updates[0];
    assert_eq!(
        update["body"]["sessionId"], session_id,
        "the update carries the session again, so it stands whatever the server merges"
    );
    assert_eq!(update["body"]["metadata"]["model"], "test-model");
    assert_eq!(
        update["body"]["metadata"]["gen_ai.operation.name"], "invoke_agent",
        "what the run opened with is still there at close"
    );
    assert!(
        update["body"]["metadata"].get("outcome").is_some(),
        "what the run recorded after opening reaches the trace at close: {}",
        update["body"]["metadata"]
    );
    assert!(
        update["body"]["level"].is_null(),
        "a clean run closes at no level"
    );
    assert_eq!(
        update["body"]["timestamp"], created["body"]["timestamp"],
        "the trace keeps the time its run opened"
    );
    let created_count = events
        .iter()
        .filter(|e| e["type"] == "trace-create")
        .count();
    assert_eq!(created_count, 1, "one trace for the one run");
    drop(guard);
}

#[tokio::test(flavor = "current_thread")]
async fn a_run_that_fails_closes_its_open_trace_at_level_error() {
    let port = spawn_mock();
    let (layer, guard) = install(LangfuseConfig {
        host: format!("http://127.0.0.1:{port}"),
        public_key: "pk-test".to_string(),
        secret_key: "sk-test".to_string(),
        batch_size: 100,
    })
    .expect("install");
    let subscriber = Registry::default().with(layer);

    let client = Arc::new(
        MockApiClient::new("test-model").with_errors(vec![Some("provider exploded".to_string())]),
    );
    let mut engine = BareLoop::new(client, ToolRegistry::new(), SessionConfig::default());
    let session_id = engine.session().id.to_string();

    {
        let _guard = tracing::subscriber::set_default(subscriber);
        let failed = engine.run("doomed", &RunConfig::default()).await;
        assert!(
            failed.is_err(),
            "the scripted provider failure fails the run"
        );
    }

    let drained = guard.flush(Duration::from_secs(5)).await;
    assert!(
        drained,
        "every queued envelope ships before the drain returns"
    );

    let events = run_events(&session_id);
    let created = events
        .iter()
        .find(|e| e["type"] == "trace-create")
        .expect("the trace was created when the run opened");
    assert!(
        created["body"]["level"].is_null(),
        "a trace opens before anything can fail"
    );
    let trace_id = created["body"]["id"].as_str().expect("trace id");
    let update = events
        .iter()
        .find(|e| e["type"] == "trace-update" && e["body"]["id"] == trace_id)
        .unwrap_or_else(|| panic!("the failed run updates its trace at close: {events:?}"));
    assert_eq!(
        update["body"]["level"], "ERROR",
        "the failure the run recorded reaches its trace at close"
    );
    assert_eq!(
        update["body"]["metadata"]["error.type"], "api",
        "and so does the error the span recorded: {}",
        update["body"]["metadata"]
    );
    assert_eq!(update["body"]["sessionId"], session_id);
    drop(guard);
}
