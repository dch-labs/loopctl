//! What a withheld name cannot come back as: a derived attribute or a
//! span name.
//!
//! The bridge derives `gen_ai.system` onto the run span and the tool span's
//! `GenAI` name from the recorded tool name. Both read the attributes left
//! after [`withheld_fields`](loopctl_otel::OtelConfig::withheld_fields) is
//! applied, so a withheld system is not derived back and a withheld tool
//! name never reaches the span name — the recorder sits behind the same
//! [`SpecExporter`](loopctl_otel::SpecExporter) transform the pipeline
//! builds, with both names withheld.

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
use loopctl_otel::SpecExporter;
use loopctl_otel::layer::OtelTracingLayer;
use loopctl_otel::mapping;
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

fn spans_named<'a>(spans: &'a [SpanData], name: &str) -> Vec<&'a SpanData> {
    spans.iter().filter(|span| span.name == name).collect()
}

#[tokio::test]
async fn a_withheld_system_is_not_derived_back_and_a_withheld_tool_name_stays_out_of_the_span_name()
{
    let withheld = vec![
        mapping::GEN_AI_SYSTEM.to_string(),
        mapping::TOOL_NAME_KEY.to_string(),
    ];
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
            .run("withhold these", &RunConfig::default())
            .await
            .expect("the run succeeds");
    }
    provider.force_flush().unwrap();

    let spans = EXPORTED.lock().unwrap().clone();
    let run = spans_named(&spans, "invoke_agent")
        .first()
        .copied()
        .expect("the run span");
    assert!(
        attr(run, mapping::GEN_AI_SYSTEM).is_none(),
        "a withheld system is not derived back onto the run span"
    );
    assert!(
        attr(run, mapping::REQUEST_MODEL_KEY).is_some(),
        "the model it would have been derived from is untouched"
    );

    assert_eq!(
        spans_named(&spans, "execute_tool").len(),
        1,
        "the tool span is named without the tool"
    );
    assert!(
        spans_named(&spans, "execute_tool echo").is_empty(),
        "a withheld tool name never reaches the derived span name"
    );
    let tool = spans_named(&spans, "execute_tool")
        .first()
        .copied()
        .expect("the tool span, named without the tool");
    assert!(
        attr(tool, mapping::TOOL_NAME_KEY).is_none(),
        "nor the span's attributes"
    );
    assert!(
        attr(tool, loopctl::tracing_spans::fields::TOOL_CALL_ID).is_some(),
        "while the call id beside it stays"
    );
}
