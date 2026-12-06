//! The headers an OTLP/HTTP export carries when none are configured:
//! exactly the `SDK`'s own, asserted against a listener.
//!
//! An empty `OtelConfig::headers` must leave the builder untouched, so the
//! request is byte for byte what it was before the field existed — the
//! defaults present, and nothing of a host's credentials invented. This is
//! the default-features counterpart of `export_headers.rs`: a second
//! configuration needs a second process, because
//! [`install`](loopctl_otel::install) claims the globals once.

#![allow(clippy::expect_used, clippy::missing_panics_doc, clippy::unwrap_used)]

#[path = "common/collector.rs"]
mod collector;

use std::collections::BTreeMap;
use std::sync::Arc;

use collector::{spawn_collector, take_path};
use loopctl::metrics::MetricsRegistry;
use loopctl_otel::OtelConfig;
use loopctl_otel::OtelMetricsMode;
use opentelemetry::trace::Tracer as _;

/// The header names the `SDK` puts on every export on its own, and nothing
/// else: the set an empty configuration must arrive with.
const DEFAULT_HEADER_NAMES: &[&str] = &[
    "accept",
    "content-length",
    "content-type",
    "host",
    "user-agent",
];

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_empty_header_list_leaves_the_default_headers() {
    let (base, receiver) = spawn_collector();
    let mut unclaimed = Vec::new();
    let registry = Arc::new(MetricsRegistry::default());
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        metrics: Some(OtelMetricsMode::Pipeline),
        registry: Some(Arc::clone(&registry)),
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");
    assert!(
        OtelConfig::default().headers.is_empty(),
        "the default under test carries no headers"
    );

    opentelemetry::global::tracer("default-probe-scope").in_span("default-probe", |_| {});
    let descriptor =
        loopctl::metrics::registry::lookup("loopctl.tools.calls").expect("a declared catalog row");
    registry.counter_add(descriptor, BTreeMap::default(), 1);
    loopctl_otel::export_metrics(None, &registry).expect("a metrics pipeline is installed");
    guard
        .force_flush()
        .expect("both providers deliver to the listener");

    for path in ["/v1/traces", "/v1/metrics"] {
        let delivery = take_path(&receiver, &mut unclaimed, path);
        let names: Vec<&str> = delivery.headers.keys().map(String::as_str).collect();
        assert_eq!(
            names, DEFAULT_HEADER_NAMES,
            "a {path} request with no configured headers carries exactly the SDK's own"
        );
        assert_eq!(
            delivery.headers.get("content-type").map(String::as_str),
            Some("application/x-protobuf"),
            "the protobuf content type is the SDK's, not something a host must supply"
        );
        assert!(
            delivery
                .headers
                .get("user-agent")
                .is_some_and(|agent| agent.starts_with("OTel-OTLP-Exporter-Rust/")),
            "the exporter names itself: {:?}",
            delivery.headers.get("user-agent")
        );
    }
}
