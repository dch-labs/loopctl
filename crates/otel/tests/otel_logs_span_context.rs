//! A record emitted inside an exported span carries that span's `trace_id`
//! and `span_id`: the correlation a trace view's logs query keys on, which
//! the bridge reads from the current span as it builds the record.
//!
//! One `install` per binary: the global subscriber is set once per process.

#![cfg(feature = "logs")]
#![allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::missing_panics_doc,
    clippy::panic,
    clippy::unwrap_used
)]

#[path = "common/collector.rs"]
mod collector;

use collector::{spawn_collector, take_path};
use loopctl_otel::{LogsExport, OtelConfig};
use opentelemetry_proto::tonic::collector::logs::v1::ExportLogsServiceRequest;
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::trace::v1::Span;
use prost::Message as _;

/// The span named `name` in a trace delivery, for a probe that emitted one.
fn span_named<'a>(request: &'a ExportTraceServiceRequest, name: &str) -> &'a Span {
    request
        .resource_spans
        .iter()
        .flat_map(|resource| resource.scope_spans.iter())
        .flat_map(|scope| scope.spans.iter())
        .find(|span| span.name == name)
        .unwrap_or_else(|| {
            panic!(
                "no {name:?} span reached the collector: {:?}",
                request.resource_spans
            )
        })
}

#[test]
fn test_log_records_carry_span_context() {
    let (base, receiver) = spawn_collector();
    let mut unclaimed = Vec::new();
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        logs: Some(LogsExport),
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");

    let span = tracing::info_span!(target: "loopctl", "logs-probe");
    let entered = span.enter();
    tracing::info!(target: "loopctl", "inside the span");
    drop(entered);
    drop(span);
    drop(guard);

    let traces = take_path(&receiver, &mut unclaimed, "/v1/traces");
    let spans =
        ExportTraceServiceRequest::decode(traces.body.as_slice()).expect("the traces body decodes");
    let probe = span_named(&spans, "logs-probe");
    assert_eq!(probe.trace_id.len(), 16, "a trace id is sixteen bytes");
    assert_eq!(probe.span_id.len(), 8, "a span id is eight bytes");

    let logs = take_path(&receiver, &mut unclaimed, "/v1/logs");
    let records =
        ExportLogsServiceRequest::decode(logs.body.as_slice()).expect("the logs body decodes");
    let record = &records.resource_logs[0].scope_logs[0].log_records[0];
    assert_eq!(
        record.trace_id, probe.trace_id,
        "the record carries its span's trace id"
    );
    assert_eq!(
        record.span_id, probe.span_id,
        "and its span's own id, which is what a trace view joins on"
    );
}
