//! A log record is filed under the span the event names as its parent, not
//! under whichever span happens to be entered when it is emitted — whether
//! that parent was ever entered or only created — and an explicit root is
//! filed under no span at all.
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

use std::collections::BTreeMap;

use collector::{spawn_collector, take_path};
use loopctl_otel::{LogsExport, OtelConfig};
use opentelemetry_proto::tonic::collector::logs::v1::ExportLogsServiceRequest;
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::any_value::Value;
use opentelemetry_proto::tonic::logs::v1::LogRecord;
use opentelemetry_proto::tonic::trace::v1::Span;
use prost::Message as _;

/// Every exported span's `(trace_id, span_id)`, by span name.
fn span_ids(request: &ExportTraceServiceRequest) -> BTreeMap<String, (&[u8], &[u8])> {
    request
        .resource_spans
        .iter()
        .flat_map(|resource| resource.scope_spans.iter())
        .flat_map(|scope| scope.spans.iter())
        .map(|span: &Span| {
            (
                span.name.clone(),
                (span.trace_id.as_slice(), span.span_id.as_slice()),
            )
        })
        .collect()
}

/// The one log record whose body is `message`.
fn record<'a>(request: &'a ExportLogsServiceRequest, message: &str) -> &'a LogRecord {
    request
        .resource_logs
        .iter()
        .flat_map(|resource| resource.scope_logs.iter())
        .flat_map(|scope| scope.log_records.iter())
        .find(|record| {
            matches!(
                record.body.as_ref().and_then(|body| body.value.as_ref()),
                Some(Value::StringValue(text)) if text == message
            )
        })
        .unwrap_or_else(|| panic!("no {message:?} record reached the collector"))
}

#[test]
fn test_a_log_record_is_filed_under_the_span_the_event_names() {
    let (base, receiver) = spawn_collector();
    let mut unclaimed = Vec::new();
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        logs: Some(LogsExport),
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");

    let entered = tracing::info_span!(target: "loopctl", "logs-entered");
    let named = tracing::info_span!(target: "loopctl", "logs-named-parent");
    let never_entered = tracing::info_span!(target: "loopctl", "logs-unentered-parent");
    let in_entered = entered.enter();
    {
        let in_named = named.enter();
        drop(in_named);
    }
    tracing::info!(target: "loopctl", parent: &named, "to the named parent");
    tracing::info!(
        target: "loopctl",
        parent: &never_entered,
        "to the parent that was never entered"
    );
    tracing::info!(target: "loopctl", parent: None, "to no span at all");
    tracing::info!(target: "loopctl", "contextual, so to the entered span");
    drop(in_entered);
    drop(entered);
    drop(named);
    drop(never_entered);
    drop(guard);

    let traces = take_path(&receiver, &mut unclaimed, "/v1/traces");
    let spans = ExportTraceServiceRequest::decode(traces.body.as_slice()).expect("decodes");
    let ids = span_ids(&spans);
    let entered = ids["logs-entered"];
    let named = ids["logs-named-parent"];
    let never_entered = ids["logs-unentered-parent"];
    assert_ne!(
        entered.1, named.1,
        "the two spans are distinct in the export"
    );

    let logs = take_path(&receiver, &mut unclaimed, "/v1/logs");
    let logs = ExportLogsServiceRequest::decode(logs.body.as_slice()).expect("decodes");
    let to_named = record(&logs, "to the named parent");
    assert_eq!(
        (to_named.trace_id.as_slice(), to_named.span_id.as_slice()),
        named,
        "a record goes under the span the event named, not the entered one"
    );
    let to_unentered = record(&logs, "to the parent that was never entered");
    assert_eq!(
        (
            to_unentered.trace_id.as_slice(),
            to_unentered.span_id.as_slice()
        ),
        never_entered,
        "a parent only created, never entered, still lends its context: the span bridge holds it"
    );
    let to_none = record(&logs, "to no span at all");
    assert!(
        to_none.trace_id.is_empty() && to_none.span_id.is_empty(),
        "an explicit root is filed under no span, whatever is entered"
    );
    let contextual = record(&logs, "contextual, so to the entered span");
    assert_eq!(
        (
            contextual.trace_id.as_slice(),
            contextual.span_id.as_slice()
        ),
        entered,
        "a contextual event is the entered span's, as before"
    );
}
