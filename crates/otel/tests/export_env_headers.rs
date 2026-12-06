//! The configured headers outrank the environment's, asserted against a
//! listener.
//!
//! `opentelemetry_otlp` merges `OTEL_EXPORTER_OTLP_HEADERS` when it builds an
//! exporter, and merges it last — so a configured pair handed to the builder
//! alone loses to an inherited one, and a host cannot replace a collector
//! credential through `OtelConfig`. The configured pairs are therefore put on
//! every request after that merge: a conflicting environment pair is replaced,
//! a non-conflicting one stands. [`install`](loopctl_otel::install) claims the
//! globals once per process, so this binary holds one test; the variable is
//! set under the crate's environment guard and restored afterwards.

#![allow(clippy::expect_used, clippy::missing_panics_doc, clippy::unwrap_used)]

#[path = "common/collector.rs"]
mod collector;

use std::collections::BTreeMap;
use std::sync::Arc;

use collector::{spawn_collector, take_path};
use loopctl::metrics::MetricsRegistry;
use loopctl::testing::EnvGuard;
use loopctl_otel::OtelConfig;
use loopctl_otel::OtelMetricsMode;
use opentelemetry::trace::Tracer as _;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn configured_headers_outrank_the_environments_and_keep_its_others() {
    // The per-signal variables outrank the general one in the `SDK`, so they
    // are cleared for the test and restored after it.
    let env = EnvGuard::acquire(&[
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
        "OTEL_EXPORTER_OTLP_METRICS_HEADERS",
    ]);
    env.set(
        "OTEL_EXPORTER_OTLP_HEADERS",
        "authorization=from-env,x-env-only=kept",
    );
    env.remove("OTEL_EXPORTER_OTLP_TRACES_HEADERS");
    env.remove("OTEL_EXPORTER_OTLP_METRICS_HEADERS");
    let (base, paths) = spawn_collector();
    let registry = Arc::new(MetricsRegistry::default());
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        headers: vec![("authorization".to_string(), "from-config".to_string())],
        metrics: Some(OtelMetricsMode::Pipeline),
        registry: Some(Arc::clone(&registry)),
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");

    opentelemetry::global::tracer("env-probe-scope").in_span("env-probe", |_| {});
    let descriptor =
        loopctl::metrics::registry::lookup("loopctl.tools.calls").expect("a declared catalog row");
    registry.counter_add(descriptor, BTreeMap::default(), 1);
    loopctl_otel::export_metrics(None, &registry).expect("a metrics pipeline is installed");
    guard
        .force_flush()
        .expect("both providers deliver to the listener");

    let mut unclaimed = Vec::new();
    for path in ["/v1/traces", "/v1/metrics"] {
        let delivery = take_path(&paths, &mut unclaimed, path);
        let header = |name: &str| delivery.headers.get(name).map(String::as_str);
        assert_eq!(
            header("authorization"),
            Some("from-config"),
            "a {path} request carries the configured credential, not the inherited one; \
             headers: {:?}",
            delivery.headers
        );
        assert_eq!(
            header("x-env-only"),
            Some("kept"),
            "a {path} request keeps the environment's non-conflicting pair"
        );
    }
    drop(guard);
}
