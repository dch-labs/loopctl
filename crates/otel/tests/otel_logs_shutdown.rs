//! A run shorter than one batch interval still delivers its records: the
//! shutdown flushes the batch worker's hold on the way out.
//!
//! The logs batch waits five seconds between exports, so a delivery that
//! arrives well before that is the shutdown's doing and not the timer's.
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

use std::time::{Duration, Instant};

use collector::{spawn_collector, take_path};
use loopctl_otel::{LogsExport, OtelConfig};
use opentelemetry_proto::tonic::collector::logs::v1::ExportLogsServiceRequest;
use opentelemetry_proto::tonic::common::v1::any_value::Value;
use prost::Message as _;

/// Well under the batch interval, and well over a loopback round trip.
const BEFORE_THE_BATCH: Duration = Duration::from_secs(3);

#[test]
fn test_shutdown_flushes_the_final_batch() {
    let (base, receiver) = spawn_collector();
    let mut unclaimed = Vec::new();
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        logs: Some(LogsExport),
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");

    tracing::info!(target: "loopctl", "a short run's only record");
    let closed = Instant::now();
    drop(guard);

    let delivery = take_path(&receiver, &mut unclaimed, "/v1/logs");
    let after = closed.elapsed();
    assert!(
        after < BEFORE_THE_BATCH,
        "the shutdown flushed the record out {after:?} after the drop, well before the batch interval could; arrived before it: {:?}",
        unclaimed
            .iter()
            .map(|delivery| delivery.path.as_str())
            .collect::<Vec<_>>()
    );
    assert_eq!(delivery.path, "/v1/logs", "and it is the logs signal");
    let request = ExportLogsServiceRequest::decode(delivery.body.as_slice())
        .expect("the body decodes as an ExportLogsServiceRequest");
    let records = &request.resource_logs[0].scope_logs[0].log_records;
    assert_eq!(records.len(), 1, "the short run's record is the batch");
    assert!(
        matches!(
            records[0].body.as_ref().and_then(|body| body.value.as_ref()),
            Some(Value::StringValue(text)) if text == "a short run's only record"
        ),
        "and it is the one the run emitted"
    );
}
