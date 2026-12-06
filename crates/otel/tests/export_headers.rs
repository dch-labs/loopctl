//! The headers an OTLP/HTTP export carries, asserted against a listener.
//!
//! A collector behind authentication refuses an export that lacks its
//! header, so the configured pairs must ride every request — traces and
//! metrics alike. [`install`](loopctl_otel::install) claims the globals
//! once per process, so this binary holds one install, shared by its pins:
//! each takes its own signal's deliveries from the one collector. The batch
//! exporter's task lives on the runtime current at install, so that runtime
//! is a process-long shared one rather than a test's own.
#![allow(clippy::expect_used, clippy::missing_panics_doc, clippy::unwrap_used)]

#[path = "common/collector.rs"]
mod collector;

use std::collections::BTreeMap;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, OnceLock};

use collector::{Delivery, spawn_collector, take_path};
use loopctl::metrics::MetricsRegistry;
use loopctl_otel::{OtelConfig, OtelMetricsMode, ShutdownGuard};
use opentelemetry::trace::Tracer as _;

/// The pairs under test: a credential a collector authenticates by, and a
/// tenant key beside it — two, so the whole list is proven to travel, not
/// the first pair alone.
const HEADERS: &[(&str, &str)] = &[
    ("authorization", "Bearer opentelemetry-collector-token"),
    ("x-tenant", "acme"),
];

/// The process's one install: the guard both pins flush through, the
/// registry the metrics pin records into, and the collector's deliveries.
struct Installed {
    guard: ShutdownGuard,
    registry: Arc<MetricsRegistry>,
    deliveries: Mutex<Deliveries>,
}

/// The collector's live receiver beside the deliveries no pin has claimed.
struct Deliveries {
    receiver: Receiver<Delivery>,
    unclaimed: Vec<Delivery>,
}

impl Deliveries {
    /// The next delivery posted to `path`, the others held for their pins.
    fn take(&mut self, path: &str) -> Delivery {
        take_path(&self.receiver, &mut self.unclaimed, path)
    }
}

/// The runtime every export task lives on, built once per process.
fn runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("the shared runtime builds")
    })
}

/// The shared install, built under the shared runtime by whichever pin
/// runs first.
fn installed() -> &'static Installed {
    static INSTALLED: OnceLock<Installed> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        let _entered = runtime().enter();
        let (base, receiver) = spawn_collector();
        let registry = Arc::new(MetricsRegistry::default());
        let guard = loopctl_otel::install(&OtelConfig {
            endpoint: base,
            headers: HEADERS
                .iter()
                .map(|(name, value)| ((*name).to_string(), (*value).to_string()))
                .collect(),
            metrics: Some(OtelMetricsMode::Pipeline),
            registry: Some(Arc::clone(&registry)),
            ..OtelConfig::default()
        })
        .expect("install claims the globals in this dedicated test binary");
        Installed {
            guard,
            registry,
            deliveries: Mutex::new(Deliveries {
                receiver,
                unclaimed: Vec::new(),
            }),
        }
    })
}

/// Every configured pair is on the request by name and value.
fn assert_carries(delivery: &Delivery) {
    for (name, value) in HEADERS {
        assert_eq!(
            delivery.headers.get(*name).map(String::as_str),
            Some(*value),
            "the {} request must carry `{name}` by name and value; headers: {:?}",
            delivery.path,
            delivery.headers
        );
    }
}

#[test]
fn the_span_exporter_carries_the_configured_headers() {
    let installed = installed();
    let _entered = runtime().enter();
    // A span through the provider `install` set globally — the route a host's
    // own spans take, not a stand-in transport.
    opentelemetry::global::tracer("header-probe-scope").in_span("header-probe", |_| {});
    installed
        .guard
        .force_flush()
        .expect("the tracer provider delivers to the listener");
    let traces = installed
        .deliveries
        .lock()
        .expect("the delivery ledger is not poisoned")
        .take("/v1/traces");
    assert_carries(&traces);
}

#[test]
fn the_metrics_exporter_carries_the_configured_headers() {
    let installed = installed();
    let _entered = runtime().enter();
    let descriptor =
        loopctl::metrics::registry::lookup("loopctl.tools.calls").expect("a declared catalog row");
    installed
        .registry
        .counter_add(descriptor, BTreeMap::default(), 1);
    loopctl_otel::export_metrics(None, &installed.registry)
        .expect("a metrics pipeline is installed");
    installed
        .guard
        .force_flush()
        .expect("the meter provider delivers to the listener");
    let metrics = installed
        .deliveries
        .lock()
        .expect("the delivery ledger is not poisoned")
        .take("/v1/metrics");
    assert_carries(&metrics);
}
