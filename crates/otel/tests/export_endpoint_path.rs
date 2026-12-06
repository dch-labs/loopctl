//! The path an OTLP/HTTP export is actually posted to, asserted against a
//! listener rather than a mock transport.
//!
//! The endpoint pins that need no listener cover the build and the URL math:
//! an unroutable endpoint refused, a collector base gaining each signal's own
//! path. That left a gap which let a pathless default endpoint ship:
//! `opentelemetry_otlp` uses a programmatically supplied endpoint verbatim, so
//! a bare `http://host:4318` posts to `/`, a collector answers `404`, and the
//! failure arrives at the closing flush of a run that had looked healthy.
//! Building is not delivering, so this test asserts delivery — one configured
//! endpoint, two signal kinds, and the service name riding inside the payload.
//! The header pins in `export_headers.rs` and `export_default_headers.rs`
//! assert delivery against the same shared listener.
//!
//! [`install`] claims the global subscriber and the `OTel` globals, both
//! once-per-process, so this binary holds exactly one test.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::missing_panics_doc,
    clippy::panic,
    clippy::unwrap_used
)]

#[path = "common/collector.rs"]
mod collector;

use std::collections::BTreeMap;
use std::sync::Arc;

use collector::{spawn_collector, take_path};
use loopctl::metrics::MetricsRegistry;
use loopctl_otel::OtelConfig;
use loopctl_otel::OtelMetricsMode;
use opentelemetry::trace::Tracer as _;

/// The `service.name` under test: what the config sets and what the payload
/// must carry, so the two cannot drift apart.
const SERVICE_NAME: &str = "path-contract";

/// One configured endpoint delivers each signal at its own path.
///
/// Both exporters are built from the same `OtelConfig::endpoint`, and OTLP/HTTP
/// names `/v1/traces` and `/v1/metrics`. A collector answering both request lines
/// here is the proof that one endpoint can serve two signals; a `/` in either
/// position is the bug this test exists to keep dead.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_configured_endpoint_delivers_each_signal_at_its_own_path() {
    let (base, paths) = spawn_collector();
    let registry = Arc::new(MetricsRegistry::default());
    let guard = loopctl_otel::install(&OtelConfig {
        endpoint: base,
        service_name: SERVICE_NAME.to_string(),
        metrics: Some(OtelMetricsMode::Pipeline),
        registry: Some(Arc::clone(&registry)),
        ..OtelConfig::default()
    })
    .expect("install claims the globals in this dedicated test binary");

    // A span through the provider `install` set globally — the route a host's
    // own spans take, not a stand-in transport. The scope name deliberately
    // differs from the service name: a payload that mentions only the scope
    // proves nothing about the resource.
    opentelemetry::global::tracer("path-probe-scope").in_span("path-probe", |_| {});

    // A series through the registry into the meter pipeline, which is what
    // `Pipeline` mode exists to deliver.
    let descriptor =
        loopctl::metrics::registry::lookup("loopctl.tools.calls").expect("a declared catalog row");
    registry.counter_add(descriptor, BTreeMap::default(), 1);
    loopctl_otel::export_metrics(None, &registry).expect("a metrics pipeline is installed");

    guard
        .force_flush()
        .expect("both providers deliver to the listener");

    // Claimed by path rather than read in arrival order: a batch processor may
    // post more than once per signal, and a second traces post must not starve
    // the metrics read. Each claim panics, naming what arrived instead, when
    // its signal never reaches the collector.
    let mut unclaimed = Vec::new();
    let traces = take_path(&paths, &mut unclaimed, "/v1/traces");
    let metrics = take_path(&paths, &mut unclaimed, "/v1/metrics");

    // Arriving is not the whole contract. A wrapper that leaves `set_resource`
    // to the SDK's no-op default ships a batch that reaches the collector
    // carrying no `service.name`, and the backend invents a service to file it
    // under — invisible from the client, and unrecoverable in the UI.
    assert!(
        contains(&traces.body, SERVICE_NAME.as_bytes()),
        "the configured service.name must travel with the spans; a payload without it \
         arrives and is filed under a placeholder service"
    );
    assert!(
        !metrics.body.is_empty(),
        "the metrics delivery carries an encoded payload, not an empty post"
    );

    drop(guard);
}

/// Whether `haystack` holds `needle`, on bytes a protobuf payload keeps raw.
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}
