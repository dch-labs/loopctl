//! End-to-end for the `OpenTelemetry` trace route: a real engine run, the
//! real layer and flusher, a hand-rolled mock of both Langfuse doors —
//! the batched-ingest endpoint and the scores API — and the real
//! `tracing-opentelemetry` layer over an in-memory exporter, so the trace
//! id the scores must name is the one the bridge itself assigned. The
//! stock layer sits on the registry itself, innermost, and attaches each
//! span's context as the span is entered; the route reads the run's trace
//! id off that ambient context on the run span's first enter.

#![cfg(feature = "otel")]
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

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use loopctl::config::SessionConfig;
use loopctl::engine::{BareLoop, RunConfig, core::Loop};
use loopctl::metrics::MetricsObserver;
use loopctl::testing::{MockApiClient, MockResponse};
use loopctl::tool::ToolRegistry;
use loopctl_langfuse::{LangfuseConfig, LangfuseGuard, LangfuseLayer, TraceRoute, install};
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider, SpanData};
use serde_json::{Value, json};
use tracing_subscriber::Registry;
use tracing_subscriber::layer::SubscriberExt;

/// Every envelope the mock's batched-ingest door received.
static BATCH: Mutex<Vec<Value>> = Mutex::new(Vec::new());

/// Every body the mock's scores door received.
static SCORES: Mutex<Vec<Value>> = Mutex::new(Vec::new());

/// The doors are process-wide, so the tests take turns.
static DOORS: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

fn spawn_mock() -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind on an ephemeral port");
    let port = listener.local_addr().expect("assigned port").port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { break };
            // A connection that fails mid-answer is that request's loss;
            // the next connection is served all the same.
            answer(stream).ok();
        }
    });
    port
}

/// Answer one request, recording its body first: the batched-ingest door
/// gets the 207 an empty success list earns, the scores door a 200 with a
/// minted id.
fn answer(mut stream: TcpStream) -> std::io::Result<()> {
    let mut head = Vec::new();
    let mut byte = [0_u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte)? == 0 {
            return Ok(());
        }
        head.push(byte[0]);
    }
    let head = String::from_utf8_lossy(&head).to_string();
    let length: usize = head
        .lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(|rest| rest.trim().parse().unwrap_or(0))
        })
        .unwrap_or(0);
    let mut body = vec![0_u8; length];
    stream.read_exact(&mut body)?;
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    assert!(
        head.to_ascii_lowercase().contains("authorization: basic "),
        "both doors take the same Basic auth pair"
    );
    let path = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or_default()
        .to_string();
    let (status, ack) = if path.ends_with("/api/public/ingestion") {
        if let Some(batch) = body.get("batch").and_then(Value::as_array) {
            BATCH
                .lock()
                .expect("the batch door")
                .extend(batch.iter().cloned());
        }
        (
            "207 Multi-Status",
            "{\"successes\":[],\"errors\":[]}".to_string(),
        )
    } else if path.ends_with("/api/public/scores") {
        SCORES.lock().expect("the scores door").push(body);
        ("200 OK", json!({ "id": uuid::Uuid::new_v4() }).to_string())
    } else {
        ("404 Not Found", "{}".to_string())
    };
    let response = format!(
        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\nconnection: close\r\n\
         content-length: {}\r\n\r\n{ack}",
        ack.len()
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

/// The bridge as a host installs it: the stock `tracing-opentelemetry`
/// layer over a tracer whose ended spans land in memory, with the
/// provider beside it for the flush a host's shutdown performs.
fn otel_layer(
    exporter: &InMemorySpanExporter,
) -> (
    tracing_opentelemetry::OpenTelemetryLayer<Registry, opentelemetry_sdk::trace::SdkTracer>,
    SdkTracerProvider,
) {
    let provider = SdkTracerProvider::builder()
        .with_simple_exporter(exporter.clone())
        .build();
    (
        tracing_opentelemetry::layer().with_tracer(provider.tracer("loopctl-langfuse-test")),
        provider,
    )
}

/// The config under test: every run's trace carried over `OpenTelemetry`.
fn otel_routed(port: u16) -> LangfuseConfig {
    LangfuseConfig {
        host: format!("http://127.0.0.1:{port}"),
        public_key: "pk-test".to_string(),
        secret_key: "sk-test".to_string(),
        batch_size: 100,
        trace_route: TraceRoute::OpenTelemetry,
    }
}

/// One run of one turn, ending the turn — a run span with a turn beneath
/// it, and nothing else.
async fn one_turn_run(observer: Arc<MetricsObserver>) {
    let client = Arc::new(
        MockApiClient::new("test-model").with_responses(vec![MockResponse {
            text: "done".to_string(),
            tool_call: None,
            stop_reason: "end_turn".to_string(),
        }]),
    );
    let mut engine = BareLoop::new(client, ToolRegistry::new(), SessionConfig::default())
        .with_observer(observer);
    engine
        .run("otel route e2e", &RunConfig::default())
        .await
        .expect("the run succeeds");
}

/// Install the layer with the route set and the observer as its score
/// source, as a host wires it.
fn installed_layer(port: u16, observer: &Arc<MetricsObserver>) -> (LangfuseLayer, LangfuseGuard) {
    let (layer, guard) = install(otel_routed(port)).expect("install");
    let source = Arc::clone(observer);
    let layer = layer.with_metrics_source(Arc::new(move || Some(source.snapshot())));
    (layer, guard)
}

/// The trace id the bridge gave the run span, as the server stores it.
fn exported_run_trace_id(exporter: &InMemorySpanExporter) -> String {
    let spans = exporter
        .get_finished_spans()
        .expect("the in-memory exporter holds its spans");
    let run = spans
        .iter()
        .find(|span: &&SpanData| span.name == "agent.run")
        .expect("the bridge exported the run span");
    run.span_context.trace_id().to_string()
}

/// What the carried route leaves at both doors, asserted once for each
/// registration order: no batch envelope at all, and every score one
/// request to the scores API under the trace id the bridge assigned.
fn assert_only_scores_under_the_exported_trace(exporter: &InMemorySpanExporter) {
    let batch = BATCH.lock().expect("the batch door").clone();
    assert!(
        batch.is_empty(),
        "no trace or observation envelope leaves on this route — the exporter \
         carries them: {batch:?}"
    );
    let scores = SCORES.lock().expect("the scores door").clone();
    assert!(
        !scores.is_empty(),
        "the run's scores leave, each a request of its own"
    );
    let bridge_id = exported_run_trace_id(exporter);
    assert_eq!(
        bridge_id.len(),
        32,
        "the bridge's trace id as 32 hex: {bridge_id}"
    );
    assert!(
        scores.iter().all(|score| score["traceId"] == bridge_id),
        "every score names the trace the server holds under the bridge's id \
         {bridge_id}: {scores:?}"
    );
    for name in ["outcome", "input_tokens", "token_total", "total_turns"] {
        assert!(
            scores.iter().any(|score| score["name"] == name),
            "the standard set rides; missing {name}: {scores:?}"
        );
    }
    let outcome = scores
        .iter()
        .find(|score| score["name"] == "outcome")
        .expect("outcome");
    assert_eq!(
        outcome["value"], "success",
        "a categorical score carries its label in `value`, where the scores API \
         reads it — `stringValue` is refused there"
    );
    assert!(
        outcome.get("stringValue").is_none(),
        "no `stringValue` on the scores API: {outcome}"
    );
    assert_eq!(outcome["dataType"], "CATEGORICAL");
    let input = scores
        .iter()
        .find(|score| score["name"] == "input_tokens")
        .expect("input_tokens");
    assert_eq!(input["dataType"], "NUMERIC");
    assert!(
        input["value"].is_number(),
        "a numeric score carries its figure"
    );
    assert!(
        scores
            .iter()
            .all(|score| score.get("id").is_none() && score.get("source").is_none()),
        "the API mints the id and records the source itself: {scores:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn on_the_otel_route_only_the_scores_leave_under_the_bridge_s_trace_id() {
    // The exporter on the registry, the Langfuse route outside it: the
    // only order the stock layer allows, and the one a host ends up with.
    let _doors = DOORS.lock().await;
    BATCH.lock().expect("the batch door").clear();
    SCORES.lock().expect("the scores door").clear();
    let port = spawn_mock();
    let exporter = InMemorySpanExporter::default();
    let observer = Arc::new(MetricsObserver::new());
    let (layer, guard) = installed_layer(port, &observer);
    let (otel, provider) = otel_layer(&exporter);
    let subscriber = Registry::default().with(otel).with(layer);
    {
        let _default = tracing::subscriber::set_default(subscriber);
        one_turn_run(Arc::clone(&observer)).await;
    }
    // The bridge hands ended spans to the runtime; the flush a host's
    // shutdown performs is what lands them in the exporter.
    provider
        .force_flush()
        .expect("the bridge flushes its ended spans");
    assert!(
        guard.flush(Duration::from_secs(5)).await,
        "every queued request ships before the drain returns"
    );
    assert_only_scores_under_the_exported_trace(&exporter);
}

#[tokio::test(flavor = "current_thread")]
async fn a_run_without_an_otel_context_is_created_at_its_close_on_the_ingest_route() {
    // No exporter anywhere: nothing carried the run, so nothing left when
    // it opened, and the close creates the trace on the ingest route with
    // the scores in its batch — once, since nothing was sent to pair with.
    let _doors = DOORS.lock().await;
    BATCH.lock().expect("the batch door").clear();
    SCORES.lock().expect("the scores door").clear();
    let port = spawn_mock();
    let observer = Arc::new(MetricsObserver::new());
    let (layer, guard) = installed_layer(port, &observer);
    let subscriber = Registry::default().with(layer);
    {
        let _default = tracing::subscriber::set_default(subscriber);
        one_turn_run(Arc::clone(&observer)).await;
    }
    assert!(
        guard.flush(Duration::from_secs(5)).await,
        "every queued request ships before the drain returns"
    );

    let scores = SCORES.lock().expect("the scores door").clone();
    assert!(
        scores.is_empty(),
        "nothing takes the scores door: {scores:?}"
    );
    let batch = BATCH.lock().expect("the batch door").clone();
    let types: Vec<&str> = batch.iter().filter_map(|e| e["type"].as_str()).collect();
    assert_eq!(
        types.iter().filter(|kind| **kind == "trace-create").count(),
        1,
        "created at the close, once: {types:?}"
    );
    assert!(
        types.contains(&"generation-create"),
        "the turn observation rides: {types:?}"
    );
    assert!(
        types.contains(&"score-create"),
        "the scores ride the batch: {types:?}"
    );
    let trace_ids: Vec<&str> = batch
        .iter()
        .filter(|e| e["type"] == "trace-create")
        .filter_map(|e| e["body"]["id"].as_str())
        .collect();
    let id = trace_ids.first().copied().expect("a trace id");
    assert!(
        uuid::Uuid::parse_str(id).is_ok(),
        "the layer mints a uuid on this route: {id}"
    );
    assert!(
        batch
            .iter()
            .filter(|e| e["type"] == "score-create")
            .all(|e| e["body"]["traceId"] == id),
        "the batched scores name that same trace"
    );
}
