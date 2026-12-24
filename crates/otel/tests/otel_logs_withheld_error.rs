//! A withheld field leaves no trace in the exported log record whatever its
//! type — an error value included, which the appender would otherwise export
//! as `exception.message` under that name, dropping the field name a
//! by-key filter could have matched. The bridge rebuilds such an event before
//! the appender sees it; an event that records an error value is the one
//! case rebuilt down to its message alone, since an error cannot be re-recorded
//! under the appender's name. A kept error field still exports as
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
use std::time::{Duration, Instant};

/// Every `/v1/logs` delivery until one carries a record for each body, or
/// none does before the deadline.
///
/// The SDK batches on its own schedule, so two events emitted back to back
/// may arrive in one export or in two; the pins read records, not batches.
fn collect_until(
    receiver: &std::sync::mpsc::Receiver<collector::Delivery>,
    unclaimed: &mut Vec<collector::Delivery>,
    bodies: &[&str],
) -> Vec<ExportLogsServiceRequest> {
    let deadline = Instant::now()
        .checked_add(Duration::from_secs(15))
        .expect("the deadline fits on the clock");
    let mut deliveries = Vec::new();
    let mut seen = Vec::new();
    loop {
        let delivery = take_path(receiver, unclaimed, "/v1/logs");
        let logs = ExportLogsServiceRequest::decode(delivery.body.as_slice()).expect("decodes");
        for body in bodies {
            let arrived = logs
                .resource_logs
                .iter()
                .flat_map(|resource| resource.scope_logs.iter())
                .flat_map(|scope| scope.log_records.iter())
                .any(|record| {
                    matches!(
                        record.body.as_ref().and_then(|body| body.value.as_ref()),
                        Some(Value::StringValue(text)) if text == *body
                    )
                });
            if arrived && !seen.contains(body) {
                seen.push(*body);
            }
        }
        deliveries.push(logs);
        if seen.len() == bodies.len() || Instant::now() > deadline {
            return deliveries;
        }
    }
}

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

    let deliveries = collect_until(
        &receiver,
        &mut unclaimed,
        &[
            "a message beside a withheld error",
            "a message beside a kept error",
        ],
    );
    let everything = format!("{deliveries:?}");
    assert!(
        !everything.contains("s3cret-error-text"),
        "the withheld error's text is nowhere in the export: not as exception.message, not as an attribute"
    );
    let reduced: Vec<&LogRecord> = deliveries
        .iter()
        .flat_map(|logs| records_with_body(logs, "a message beside a withheld error"))
        .collect();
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
    let kept_records: Vec<&LogRecord> = deliveries
        .iter()
        .flat_map(|logs| records_with_body(logs, "a message beside a kept error"))
        .collect();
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
