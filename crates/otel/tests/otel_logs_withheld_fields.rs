//! A field named in `withheld_fields` is dropped from an exported log
//! record as it is from a span's — and, as on a span, every other field stays:
//! the bridge rebuilds the event without the withheld field before the
//! appender sees it, where the field's name still exists. An event's message
//! is the record's body and is never withheld.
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
use opentelemetry_proto::tonic::common::v1::KeyValue;
use opentelemetry_proto::tonic::common::v1::any_value::Value;
use opentelemetry_proto::tonic::logs::v1::LogRecord;
use prost::Message as _;

/// Every attribute of `record`, by key.
fn attributes(record: &LogRecord) -> Vec<(&str, &str)> {
    record
        .attributes
        .iter()
        .map(|KeyValue { key, value, .. }: &KeyValue| {
            let text = match value.as_ref().and_then(|value| value.value.as_ref()) {
                Some(Value::StringValue(text)) => text.as_str(),
                _ => "",
            };
            (key.as_str(), text)
        })
        .collect()
}

#[test]
fn test_a_withheld_field_name_leaves_no_log_record_attribute() {
    let (base, receiver) = spawn_collector();
    let mut unclaimed = Vec::new();
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        logs: Some(LogsExport),
        withheld_fields: vec!["secret_attr".to_string()],
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");

    let span = tracing::info_span!(target: "loopctl", "withheld-logs");
    let entered_guard = span.enter();
    tracing::info!(
        target: "loopctl",
        secret_attr = "s3cret-attribute-value",
        plain_attr = "plain-value",
        payload = &b"\x01\x02\x03"[..],
        retries = 3_u64,
        enormous = u64::MAX,
        "a message that still says s3cret-attribute-value"
    );
    drop(entered_guard);
    drop(span);
    drop(guard);

    let logs = take_path(&receiver, &mut unclaimed, "/v1/logs");
    let logs = ExportLogsServiceRequest::decode(logs.body.as_slice()).expect("decodes");
    let record = logs
        .resource_logs
        .iter()
        .flat_map(|resource| resource.scope_logs.iter())
        .flat_map(|scope| scope.log_records.iter())
        .find(|record: &&LogRecord| {
            matches!(
                record.body.as_ref().and_then(|body| body.value.as_ref()),
                Some(Value::StringValue(text)) if text == "a message that still says s3cret-attribute-value"
            )
        })
        .unwrap_or_else(|| panic!("no record for the event reached the collector"));
    let attributes = attributes(record);
    assert!(
        !attributes.iter().any(|(key, _)| *key == "secret_attr"),
        "a field named in withheld_fields is no log-record attribute: {attributes:?}"
    );
    assert!(
        !attributes
            .iter()
            .any(|(_, value)| value.contains("s3cret-attribute-value")),
        "and its value is in no attribute either: {attributes:?}"
    );
    assert!(
        attributes.contains(&("plain_attr", "plain-value")),
        "every other field rides the record, as a span keeps its other attributes: {attributes:?}"
    );
    assert!(
        matches!(
            record
                .attributes
                .iter()
                .find(|kv| kv.key == "payload")
                .and_then(|kv| kv.value.as_ref())
                .and_then(|value| value.value.as_ref()),
            Some(Value::BytesValue(bytes)) if bytes.as_slice() == [0x01, 0x02, 0x03]
        ),
        "a byte field is still bytes after the rebuild, not the debug text of a byte slice: {attributes:?}"
    );
    assert!(
        matches!(
            record
                .attributes
                .iter()
                .find(|kv| kv.key == "retries")
                .and_then(|kv| kv.value.as_ref())
                .and_then(|value| value.value.as_ref()),
            Some(Value::IntValue(3))
        ),
        "a number field is still a number after the rebuild, not a string of one: {attributes:?}"
    );
    assert!(
        matches!(
            record
                .attributes
                .iter()
                .find(|kv| kv.key == "enormous")
                .and_then(|kv| kv.value.as_ref())
                .and_then(|value| value.value.as_ref()),
            Some(Value::StringValue(text)) if text == "18446744073709551615"
        ),
        "a u64 above i64::MAX is text on every path, the appender's attribute type being signed: {attributes:?}"
    );
    assert!(
        format!("{record:?}").contains("a message that still says s3cret-attribute-value"),
        "the message is the record's body, not an attribute: withholding by name never touches it"
    );
}
