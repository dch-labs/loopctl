//! What a collector receives for the `logs` feature: the host's `tracing`
//! events as `OTLP` log records, posted to `<base>/v1/logs` over HTTP
//! protobuf, under the resource's `service.name`, with the configured
//! headers on the request as on every other signal's.
//!
//! One `install` per binary: the global subscriber is set once per process,
//! the same pattern `export_default_headers` uses.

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
use opentelemetry_proto::tonic::common::v1::{AnyValue, KeyValue};
use prost::Message as _;

/// The one string a `KeyValue` or `AnyValue` carries, for a probe that knows
/// the exporter emits strings and nothing else.
fn string_of(value: &AnyValue) -> &str {
    match &value.value {
        Some(Value::StringValue(text)) => text.as_str(),
        _ => panic!("the probe's value is a string: {value:?}"),
    }
}

/// The resource attribute `key` names, as the request spells it.
fn attribute<'a>(attributes: &'a [KeyValue], key: &str) -> Option<&'a str> {
    attributes
        .iter()
        .find(|pair| pair.key == key)
        .and_then(|pair| pair.value.as_ref())
        .map(string_of)
}

#[test]
fn test_otlp_logs_post_to_v1_logs() {
    let (base, receiver) = spawn_collector();
    let mut unclaimed = Vec::new();
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        service_name: "logs-probe".to_string(),
        headers: vec![("x-tenant".to_string(), "acme".to_string())],
        logs: Some(LogsExport),
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");

    tracing::info!(target: "loopctl", "hello from the logs pipeline");
    drop(guard);

    let delivery = take_path(&receiver, &mut unclaimed, "/v1/logs");
    assert_eq!(
        delivery.headers.get("content-type").map(String::as_str),
        Some("application/x-protobuf"),
        "the logs request is the SDK's protobuf export"
    );
    assert_eq!(
        delivery.headers.get("x-tenant").map(String::as_str),
        Some("acme"),
        "a configured header rides the logs request as it rides the others"
    );
    let request = ExportLogsServiceRequest::decode(delivery.body.as_slice())
        .expect("the body decodes as an ExportLogsServiceRequest");
    let resource = request.resource_logs[0]
        .resource
        .as_ref()
        .expect("the records ride under a resource");
    assert_eq!(
        attribute(&resource.attributes, "service.name"),
        Some("logs-probe"),
        "the resource names the service the config named"
    );
    let records = &request.resource_logs[0].scope_logs[0].log_records;
    assert_eq!(records.len(), 1, "one event, one record");
    assert_eq!(
        records[0].body.as_ref().map(string_of),
        Some("hello from the logs pipeline"),
        "the event's message is the record's body"
    );
    assert!(
        records[0].trace_id.is_empty() && records[0].span_id.is_empty(),
        "an event outside any span carries no trace context"
    );
}
