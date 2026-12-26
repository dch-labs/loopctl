//! A log record keeps the ids of the span the event names under a *scoped*
//! subscriber — installed with `set_default`, where a layer callback's
//! ambient dispatcher lookup answers none — whether that parent was entered
//! or only created.
//!
//! One composed subscriber per binary; nothing is installed globally. The
//! subscriber is dropped with the scope, and its providers flush on their
//! last drop, so the collector reads what the scoped installation exported.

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
use tracing_subscriber::Registry;
use tracing_subscriber::filter::{LevelFilter, Targets};
use tracing_subscriber::layer::SubscriberExt;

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
fn test_a_named_parent_lends_its_ids_under_a_scoped_subscriber() {
    let (base, receiver) = spawn_collector();
    let mut unclaimed = Vec::new();
    let layer = loopctl_otel::otel_layer(&OtelConfig {
        endpoint: base,
        logs: Some(LogsExport),
        ..OtelConfig::default()
    })
    .expect("the layer builds without claiming any global");
    let subscriber = Registry::default()
        .with(layer)
        .with(Targets::new().with_target("loopctl", LevelFilter::DEBUG));
    let scoped = tracing::subscriber::set_default(subscriber);
    {
        let entered = tracing::info_span!(target: "loopctl", "scoped-entered");
        let named = tracing::info_span!(target: "loopctl", "scoped-named-parent");
        let never_entered = tracing::info_span!(target: "loopctl", "scoped-unentered-parent");
        let in_entered = entered.enter();
        let in_named = named.enter();
        tracing::info!(
            target: "loopctl",
            parent: &named,
            "to the named parent under a scoped subscriber"
        );
        tracing::info!(
            target: "loopctl",
            parent: &never_entered,
            "to the unentered parent under a scoped subscriber"
        );
        drop(in_named);
        drop(in_entered);
        drop(entered);
        drop(named);
        drop(never_entered);
    }
    drop(scoped);

    let traces = take_path(&receiver, &mut unclaimed, "/v1/traces");
    let spans = ExportTraceServiceRequest::decode(traces.body.as_slice()).expect("decodes");
    let ids = span_ids(&spans);
    let named = ids["scoped-named-parent"];
    let never_entered = ids["scoped-unentered-parent"];

    let logs = take_path(&receiver, &mut unclaimed, "/v1/logs");
    let logs = ExportLogsServiceRequest::decode(logs.body.as_slice()).expect("decodes");
    let to_named = record(&logs, "to the named parent under a scoped subscriber");
    assert_eq!(
        (to_named.trace_id.as_slice(), to_named.span_id.as_slice()),
        named,
        "under a scoped subscriber too, a record goes under the span the event named"
    );
    let to_unentered = record(&logs, "to the unentered parent under a scoped subscriber");
    assert_eq!(
        (
            to_unentered.trace_id.as_slice(),
            to_unentered.span_id.as_slice()
        ),
        never_entered,
        "and a parent only created, never entered, still lends its context"
    );
}
