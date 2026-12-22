//! A log event inside a telemetry-suppressed scope is not exported, whatever
//! its parent: the replacement context an explicit root or a named parent is
//! filed under carries the ambient suppression, as the ambient context itself
//! would have.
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
use opentelemetry_proto::tonic::common::v1::any_value::Value;
use prost::Message as _;

/// Every record's body, in export order.
fn bodies(request: &ExportLogsServiceRequest) -> Vec<&str> {
    request
        .resource_logs
        .iter()
        .flat_map(|resource| resource.scope_logs.iter())
        .flat_map(|scope| scope.log_records.iter())
        .filter_map(
            |record| match record.body.as_ref().and_then(|body| body.value.as_ref()) {
                Some(Value::StringValue(text)) => Some(text.as_str()),
                _ => None,
            },
        )
        .collect()
}

#[test]
fn test_a_log_event_inside_a_suppressed_scope_is_not_exported_whatever_its_parent() {
    let (base, receiver) = spawn_collector();
    let mut unclaimed = Vec::new();
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        logs: Some(LogsExport),
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");

    let named = tracing::info_span!(target: "loopctl", "logs-named-parent");
    let suppressed = opentelemetry::Context::current()
        .with_telemetry_suppressed()
        .attach();
    tracing::info!(target: "loopctl", parent: None, "root inside suppression");
    tracing::info!(target: "loopctl", parent: &named, "named inside suppression");
    tracing::info!(target: "loopctl", "contextual inside suppression");
    drop(suppressed);
    tracing::info!(target: "loopctl", parent: None, "root after suppression");
    tracing::info!(target: "loopctl", parent: &named, "named after suppression");
    drop(named);
    drop(guard);

    let logs = take_path(&receiver, &mut unclaimed, "/v1/logs");
    let logs = ExportLogsServiceRequest::decode(logs.body.as_slice()).expect("decodes");
    assert_eq!(
        bodies(&logs),
        vec!["root after suppression", "named after suppression"],
        "the suppressed scope drops every record whatever its parent, and the scope's end exports again"
    );
}
