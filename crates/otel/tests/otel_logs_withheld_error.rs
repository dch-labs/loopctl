//! A withheld field leaves no trace in the exported log record whatever its
//! type — an error value included, which the appender would otherwise export
//! as `exception.message` under that name, dropping the field name a
//! by-key filter could have matched. The bridge reduces such an event to its
//! message before the appender sees it; a kept error field still exports as
//! `exception.message`, unchanged.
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

/// Every record whose body is the given text.
fn records_with_body<'a>(logs: &'a ExportLogsServiceRequest, body: &str) -> Vec<&'a LogRecord> {
    logs.resource_logs
        .iter()
        .flat_map(|resource| resource.scope_logs.iter())
        .flat_map(|scope| scope.log_records.iter())
        .filter(|record| {
            matches!(
                record.body.as_ref().and_then(|body| body.value.as_ref()),
                Some(Value::StringValue(text)) if text == body
            )
        })
        .collect()
}

#[test]
fn test_a_withheld_field_recorded_as_an_error_leaves_nothing_in_the_record() {
    let (base, receiver) = spawn_collector();
    let mut unclaimed = Vec::new();
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        logs: Some(LogsExport),
        withheld_fields: vec!["secret_attr".to_string()],
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");

    let secret: &dyn std::error::Error = &std::io::Error::other("s3cret-error-text");
    tracing::error!(
        target: "loopctl",
        secret_attr = secret,
        plain_attr = "plain-value",
        "a message beside a withheld error"
    );
    let kept: &dyn std::error::Error = &std::io::Error::other("kept-error-text");
    tracing::error!(
        target: "loopctl",
        plain_error = kept,
        "a message beside a kept error"
    );
    drop(guard);

    let logs = take_path(&receiver, &mut unclaimed, "/v1/logs");
    let logs = ExportLogsServiceRequest::decode(logs.body.as_slice()).expect("decodes");
    let everything = format!("{logs:?}");
    assert!(
        !everything.contains("s3cret-error-text"),
        "the withheld error's text is nowhere in the export: not as exception.message, not as an attribute"
    );
    let reduced = records_with_body(&logs, "a message beside a withheld error");
    assert_eq!(
        reduced.len(),
        1,
        "the event itself is still logged, reduced to its message"
    );
    assert!(
        reduced[0].attributes.is_empty(),
        "every field of an event carrying a withheld one goes, so none rides the record: {:?}",
        reduced[0].attributes
    );
    let kept_records = records_with_body(&logs, "a message beside a kept error");
    assert_eq!(
        kept_records.len(),
        1,
        "the kept event is exported as it was"
    );
    assert!(
        kept_records[0]
            .attributes
            .iter()
            .any(|kv| kv.key == "exception.message"),
        "a kept error field still exports under the appender's own name: {:?}",
        kept_records[0].attributes
    );
}
