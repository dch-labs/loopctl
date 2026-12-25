//! The name `message` in `withheld_fields` withholds nothing: the message is
//! a log record's body, not an attribute, and the docs promise it is never
//! withheld by name. An event with only that name configured is exported
//! exactly as it was recorded — body, text fields, and number fields alike.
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
use opentelemetry_proto::tonic::logs::v1::LogRecord;
use prost::Message as _;

#[test]
fn test_the_name_message_in_the_withheld_list_withholds_nothing() {
    let (base, receiver) = spawn_collector();
    let mut unclaimed = Vec::new();
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        logs: Some(LogsExport),
        withheld_fields: vec!["message".to_string()],
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");

    tracing::info!(
        target: "loopctl",
        status = "ready",
        retries = 3_u64,
        enormous = u64::MAX,
        "started"
    );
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
                Some(Value::StringValue(text)) if text == "started"
            )
        })
        .unwrap_or_else(|| panic!("the event reached the collector with its body: {logs:?}"));
    let text = |key: &str| {
        record.attributes.iter().find(|kv| kv.key == key).map(|kv| {
            match kv.value.as_ref().and_then(|value| value.value.as_ref()) {
                Some(Value::StringValue(text)) => text.clone(),
                Some(Value::IntValue(number)) => number.to_string(),
                other => format!("{other:?}"),
            }
        })
    };
    assert_eq!(
        text("status").as_deref(),
        Some("ready"),
        "the text field rides the record unchanged"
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
        "the number field rides the record as a number, not as a string of one: {:?}",
        record.attributes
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
        "a u64 above i64::MAX is text even on an untouched event — the appender's own rule, not the rebuild's: {:?}",
        record.attributes
    );
}
