//! What the shipped default keeps off the wire: the turn span's `query`.
//!
//! [`OtelConfig::withheld_fields`](loopctl_otel::OtelConfig::withheld_fields)
//! defaults to the assembled prompt, so a host that enables `DEBUG` for
//! the span tree — which Langfuse's direct route requires — does not ship
//! the prompt with it. The recorder sits behind the same
//! [`SpecExporter`](loopctl_otel::SpecExporter) transform the pipeline
//! builds from the default, so the test asserts what a collector would
//! receive: no `query` on any span, the turn's index and the conversation
//! id kept on every engine span, and nothing copied from a parent onto
//! its child. The opt-out — an empty list exports the prompt as before —
//! is `otel_export`'s recorder, built with nothing withheld.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::clone_on_ref_ptr,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::missing_panics_doc,
    clippy::panic
)]

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use loopctl::config::SessionConfig;
use loopctl::engine::{BareLoop, RunConfig, core::Loop};
use loopctl::testing::{MockApiClient, MockResponse, MockToolCall};
use loopctl::tool::{Tool, ToolContext, ToolError, ToolOutput, ToolRegistry, ToolSchema};
use loopctl::tracing_spans::fields;
use loopctl_otel::layer::OtelTracingLayer;
use loopctl_otel::{OtelConfig, SpecExporter};
use opentelemetry::Value;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::error::OTelSdkResult;
use opentelemetry_sdk::trace::{SdkTracerProvider, SpanData, SpanExporter};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::{Registry, filter::LevelFilter};

/// Captured spans, appended by the recorder on every export.
static EXPORTED: Mutex<Vec<SpanData>> = Mutex::new(Vec::new());

/// In-process stand-in for the OTLP transport.
#[derive(Debug)]
struct RecordingExporter;

impl SpanExporter for RecordingExporter {
    fn export(&self, batch: Vec<SpanData>) -> impl Future<Output = OTelSdkResult> + Send {
        let mut store = EXPORTED.lock().unwrap();
        store.extend(batch);
        std::future::ready(Ok(()))
    }
}

/// A tool that echoes a fixed successful output.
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

/// One scripted tool-call turn plus the terminal reply it enables.
fn tool_turn_then_terminal() -> Vec<MockResponse> {
    vec![
        MockResponse {
            text: "calling echo".to_string(),
            tool_call: Some(MockToolCall {
                id: "call_1".to_string(),
                name: "echo".to_string(),
                input: serde_json::json!({}),
            }),
            stop_reason: "tool_use".to_string(),
        },
        MockResponse {
            text: "finished".to_string(),
            tool_call: None,
            stop_reason: "end_turn".to_string(),
        },
    ]
}

fn attr<'a>(span: &'a SpanData, key: &str) -> Option<&'a Value> {
    span.attributes
        .iter()
        .find(|kv| kv.key.as_str() == key)
        .map(|kv| &kv.value)
}

fn find_span<'a>(spans: &'a [SpanData], name: &str) -> Option<&'a SpanData> {
    spans.iter().find(|span| span.name == name)
}

#[test]
fn the_default_withholds_the_prompt_and_names_it() {
    let config = OtelConfig::default();
    assert_eq!(
        config.withheld_fields,
        vec![fields::QUERY.to_string()],
        "the assembled prompt stays off the wire unless a host asks for it"
    );
    assert!(
        format!("{config:?}").contains("\"query\""),
        "the Debug listing names what is withheld: {config:?}"
    );
}

#[tokio::test]
async fn withheld_fields_drop_the_prompt_and_keep_the_rest() {
    let withheld = OtelConfig::default().withheld_fields;
    let provider = SdkTracerProvider::builder()
        .with_simple_exporter(SpecExporter::new(RecordingExporter, withheld))
        .build();
    let otel = OtelTracingLayer::new(
        tracing_opentelemetry::layer().with_tracer(provider.tracer("test")),
        provider.clone(),
        None,
    );
    let subscriber = Registry::default().with(otel).with(
        tracing_subscriber::filter::Targets::new().with_target("loopctl", LevelFilter::DEBUG),
    );

    let client =
        Arc::new(MockApiClient::new("test-model").with_responses(tool_turn_then_terminal()));
    let registry = ToolRegistry::new();
    registry.register(EchoTool);
    let mut engine = BareLoop::new(client, registry, SessionConfig::default());

    {
        let _guard = tracing::subscriber::set_default(subscriber);
        engine
            .run("withhold me", &RunConfig::default())
            .await
            .expect("the run succeeds");
    }
    provider.force_flush().unwrap();

    let spans = EXPORTED.lock().unwrap().clone();
    let run = find_span(&spans, "invoke_agent").expect("the run span");
    let conversation =
        attr(run, fields::CONVERSATION_ID).expect("the run carries the conversation id");

    let turns: Vec<&SpanData> = spans
        .iter()
        .filter(|span| span.name == "agent.turn")
        .collect();
    assert_eq!(turns.len(), 2, "the tool turn and the terminal turn");
    for turn in &turns {
        assert!(
            attr(turn, fields::QUERY).is_none(),
            "the prompt is withheld from the turn span"
        );
        assert!(attr(turn, fields::TURN).is_some(), "the turn's index stays");
        assert_eq!(
            attr(turn, fields::CONVERSATION_ID),
            Some(conversation),
            "and so does the conversation id, as on the run span"
        );
        assert!(
            attr(turn, "gen_ai.tool.name").is_none(),
            "nothing of the tool phase is copied onto the turn"
        );
    }

    let tool = find_span(&spans, "execute_tool echo").expect("the tool span");
    assert!(
        attr(tool, "gen_ai.tool.name").is_some(),
        "the tool's own field stays"
    );
    assert_eq!(
        attr(tool, fields::CONVERSATION_ID),
        Some(conversation),
        "the tool span carries the conversation id itself, not a copy from its parent"
    );
    assert!(
        attr(tool, fields::REQUEST_MODEL).is_none(),
        "and nothing else of its parent: the model is the turn's field, never the tool's"
    );
}
