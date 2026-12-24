//! # loopctl-otel
//!
//! `OpenTelemetry` (`OTLP`) export for [loopctl](https://loopctl.rs) agent
//! loops: the engine span hierarchy (`agent.run`/`agent.turn`/`agent.tool`,
//! fields already emitted in `gen_ai.*` shape) renders as a proper trace in
//! Jaeger, Tempo, or Honeycomb — and the run's metrics rollup rides along.
//!
//! ## What this crate does
//!
//! * **Bridges, does not translate.** loopctl's emitters carry spec-shaped
//!   attribute names ([`mapping::otel_attribute`] is the identity proof);
//!   this crate only renames spans per the `GenAI` conventions
//!   (`invoke_agent`, `execute_tool <tool>`), derives span status from the
//!   recorded `outcome`/`error.type` fields, adds the coarse
//!   [`mapping::map_system`] provider, and transports everything over `OTLP`.
//! * **Installs in one call** ([`install`]) for hosts without their own
//!   subscriber, or **composes** ([`otel_layer`]) into hosts that have one.
//! * **Carries metrics two ways**: the closing `invoke_agent` span is
//!   stamped with the [`AgentMetrics`] rollup (plus, in
//!   [`OtelMetricsMode::SpanAttributes`], the subsystem registry), and
//!   [`export_metrics`] replays a [`RegistrySnapshot`] into an `OTLP` metrics
//!   pipeline for Prometheus/Grafana stacks.
//! * **Carries logs beside the spans** (feature `logs`, the `logs` field on
//!   [`OtelConfig`]): the host's `tracing` events become `OTLP` log records
//!   through the same layer it already installs, each carrying the
//!   `trace_id` and `span_id` of the span it was emitted in, so a trace view
//!   shows its logs beside it.
//!
//! ## Quick start
//!
//! ```no_run
//! use loopctl_otel::{OtelConfig, OtelMetricsMode};
//!
//! let guard = loopctl_otel::install(&OtelConfig {
//!     service_name: "my-agent".into(),
//!     metrics: Some(OtelMetricsMode::SpanAttributes),
//!     ..OtelConfig::default()
//! })
//! .expect("`OTLP` export installed");
//! // …run agent loops; spans flow to the collector…
//! drop(guard); // flushes on the way out
//! ```
//!
//! [`AgentMetrics`]: loopctl::metrics::AgentMetrics
//! [`RegistrySnapshot`]: loopctl::metrics::RegistrySnapshot

#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing,
        clippy::missing_panics_doc,
        clippy::missing_errors_doc,
        clippy::unnecessary_wraps,
        clippy::clone_on_ref_ptr,
        clippy::doc_markdown,
        clippy::field_reassign_with_default,
        clippy::used_underscore_items,
        clippy::wildcard_imports,
    )
)]

pub mod layer;
pub mod mapping;
pub mod metrics;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use http::header::{HeaderName, HeaderValue};
use opentelemetry_http::{Bytes, HttpClient, HttpError, Request, Response};

use loopctl::metrics::{AgentMetrics, MetricsObserver, MetricsRegistry};
#[cfg(feature = "logs")]
use opentelemetry::logs::{LogRecord as _, Logger as _, LoggerProvider as _};
use opentelemetry::metrics::MeterProvider as _;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::error::OTelSdkResult;
#[cfg(feature = "logs")]
use opentelemetry_sdk::logs::{
    BatchConfigBuilder, BatchLogProcessor, LogProcessor, SdkLogRecord, SdkLoggerProvider,
};
use opentelemetry_sdk::metrics::{PeriodicReader, SdkMeterProvider};
use opentelemetry_sdk::trace::{Sampler, SdkTracerProvider};
#[cfg(feature = "grpc")]
use tonic::metadata::{Ascii, AsciiMetadataKey, MetadataValue};
use tracing_subscriber::Registry;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::filter::Targets;
use tracing_subscriber::layer::SubscriberExt;

pub use layer::{OtelTracingLayer, SpecExporter};

/// How run/subsystem metrics reach the collector.
///
/// Chosen per [`OtelConfig::metrics`]; leaving the option `None` omits
/// metrics entirely and exports traces only. The two modes compose:
/// `Pipeline` keeps stamping while it also runs the meter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OtelMetricsMode {
    /// Stamp the metrics onto spans instead of a metric pipeline.
    ///
    /// The closing `invoke_agent` span carries the
    /// [`AgentMetrics`] rollup and, from
    /// the configured
    /// [`MetricsRegistry`], the
    /// subsystem snapshot as span attributes. One pipeline, zero extra
    /// threads.
    SpanAttributes,

    /// Additionally run an `OTLP` metrics pipeline beside the stamping.
    ///
    /// [`export_metrics`] replays the registry's counters, gauges, and
    /// histograms to the collector on demand — from a ticker or at run
    /// end, since the exporter is invoked rather than backgrounded. The
    /// per-run rollup stays a span attribute either way: what the
    /// pipeline moves is the subsystem store. This is the default mode.
    #[default]
    Pipeline,
}

/// Logs export, beside the spans: no knobs of its own.
///
/// Set on [`OtelConfig::logs`] to build an `OTLP` logs pipeline next to the
/// trace one — the same collector base, re-pathed to `/v1/logs`, the same
/// resource, and the same headers — and to bridge the host's `tracing`
/// events into it through the layer the host already installs. The variant
/// is a marker: everything a logs export needs is shared with the traces,
/// so a host that turns logs on has nothing further to choose.
#[cfg(feature = "logs")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LogsExport;

/// Installation knobs.
///
/// Every default aims at the local-collector development path: `OTLP`
/// over HTTP to the standard collector port, full sampling, traces
/// only. Stamping and metrics opt in by handing over the session's
/// [`loopctl::metrics::MetricsObserver`] and
/// [`loopctl::metrics::MetricsRegistry`].
#[derive(Clone)]
pub struct OtelConfig {
    /// The collector that traces and metrics are both sent to, as a **base**
    /// URL. Default `http://localhost:4318`.
    ///
    /// One endpoint configures both exporters, so a pipeline pointed at a
    /// collector cannot end up shipping spans there and metrics somewhere
    /// else — the shape the metric exporter used to reach on its own. It
    /// is honored on either transport; the default is the `OTLP`/HTTP
    /// collector port the common collectors listen on by default.
    ///
    /// Over HTTP each signal kind is delivered at its own path, and the
    /// `OTLP` SDK appends that path only for an endpoint it resolves from the
    /// environment — a programmatically supplied one is used verbatim — so
    /// this field names the collector while [`traces_endpoint`] and
    /// [`metrics_endpoint`] append `/v1/traces` and `/v1/metrics`. A full
    /// signal URL is accepted and re-pathed per signal, which is how a
    /// collector mounted behind a proxy prefix (`https://col/otlp`) is named;
    /// an empty value hands resolution back to the SDK, so
    /// `OTEL_EXPORTER_OTLP_ENDPOINT` applies with the right path per signal.
    /// gRPC takes this field verbatim: its service path belongs to the
    /// protocol.
    pub endpoint: String,

    /// gRPC transport; requires the crate's `grpc` feature. Default false.
    ///
    /// Requesting gRPC without the feature is an explicit
    /// [`OtelInstallError::Exporter`] failure, never a silent fallback
    /// to HTTP.
    pub use_grpc: bool,

    /// `OTel` resource `service.name`. Default `"loopctl"`.
    ///
    /// The identity collectors group traces under; hosts running several
    /// distinct agent services override it per install.
    pub service_name: String,

    /// Root-span sampler ratio, `0.0..=1.0`. Default `1.0`.
    ///
    /// The ratio decides whether a *root* span is recorded and child
    /// spans follow their parent, so a run that is sampled out takes its
    /// turns and tool calls with it instead of exporting orphaned
    /// children. Below `1.0` an absent trace is not evidence the run
    /// never happened, which is the trade to make knowingly.
    pub sample_ratio: f64,

    /// Metrics handling; `None` exports traces only.
    ///
    /// [`OtelMetricsMode::Pipeline`] additionally builds an
    /// `SdkMeterProvider` and installs the process-wide meter that
    /// [`export_metrics`] replays registry snapshots through.
    pub metrics: Option<OtelMetricsMode>,

    /// Logs export; `None` (default) keeps today's behaviour.
    ///
    /// `Some` builds a logs pipeline beside the traces — an `OTLP` logs
    /// exporter named off the same endpoint base (`/v1/logs`), the same
    /// resource, and the same headers — and bridges the host's `tracing`
    /// events into it through the layer this crate installs, so a host
    /// installs one subscriber and its events become log records. A record
    /// emitted inside an exported span carries that span's `trace_id` and
    /// `span_id`, which is what a trace view's logs query keys on. Requires
    /// the crate's `logs` feature; a host that leaves this `None` builds no
    /// pipeline and sends no logs, exactly as before the field existed.
    ///
    /// Enabling it opens a second egress path for event content: the bridge
    /// hands every admitted event to the logs pipeline, its fields as the
    /// record's attributes and its message as the record's body, where
    /// before only spans left the process. `withheld_fields` is honoured on
    /// both paths alike: an event that records a named field is handed to
    /// the pipeline with that field left out and every other kept, as a span
    /// is — the appender renames as it goes, an error value leaving as
    /// `exception.message` whatever field recorded it, so the bridge acts
    /// at the event, where the name still exists. An event that records an
    /// error value is kept as its message alone, since the bridge cannot
    /// re-record an error under the appender's name. The message is the
    /// body, not an attribute, and is never withheld — the name `message` in
    /// the list is ignored: a host that relies on the list keeps sensitive
    /// content out of event messages, or filters those events at its
    /// subscriber, which is the host's own filter.
    #[cfg(feature = "logs")]
    pub logs: Option<LogsExport>,

    /// Session rollup source for run-span stamping.
    ///
    /// Hand over the session's [`MetricsObserver`] and each closing run
    /// span is stamped with that run's own figures; `None` stamps nothing
    /// and the layer stays a pure span bridge. The observer is read at
    /// the run's end record rather than at export time, so one observer
    /// sustained across runs can leak neither direction: not a later
    /// run's numbers onto an earlier span, and not the last completed
    /// run's onto a span for a run that failed before its first turn.
    pub observer: Option<Arc<MetricsObserver>>,

    /// Subsystem store the exporters read.
    ///
    /// Pass the very `Arc` the metrics layer writes to: a registry of
    /// your own, or a copy made for the exporter, shows a busy process as
    /// an empty one. It is the source for `SpanAttributes`-mode stamping
    /// as well as for [`export_metrics`].
    pub registry: Option<Arc<MetricsRegistry>>,

    /// Headers sent on every export request, as `(name, value)` pairs.
    ///
    /// A collector behind authentication takes them — an `Authorization`
    /// token, a tenant key — and the values are the host's to resolve and
    /// never logged: the [`Debug`](std::fmt::Debug) listing prints the
    /// names alone. They are put on every request after the `SDK` has
    /// applied its own headers — the ones read from
    /// `OTEL_EXPORTER_OTLP_HEADERS` included — so a configured pair is the
    /// pair sent and the environment's other pairs stand. Names fold
    /// without case in configuration order, so a name given twice keeps its
    /// last value, and values travel verbatim. A name outside the header
    /// syntax, or a value outside visible `ASCII` (`0x20` through `0x7e`,
    /// so a tab fails too), fails the install rather than being sent wrong,
    /// on either transport; over gRPC the pairs ride as metadata. Empty by
    /// default, which sends exactly what was sent before this field existed.
    pub headers: Vec<(String, String)>,

    /// Span fields the bridge leaves out of the export, by attribute
    /// name. Default: the turn span's `query` alone.
    ///
    /// The bridge copies every recorded field as an attribute under its
    /// own name, and `query` is the turn's input — the user's prompt on
    /// the first turn, the previous reply or tool result afterwards, with
    /// every steering injection — which a host enables `DEBUG` to get
    /// the span tree and may still not want leaving the process, as
    /// `loopctl-langfuse` withholds it on its own route. A named field is
    /// dropped from every span that carries it, loopctl's or the host's
    /// own; nothing else moves, so a withheld turn span keeps its index,
    /// usage, and conversation id. Clear the list to export the turn
    /// input, which is what this bridge did before the field existed; add
    /// a name to withhold more. An empty or whitespace-only name is ignored.
    /// With `logs` enabled the same name governs the logs path: an event
    /// that records it is exported with that field left out and every other
    /// kept, as a span is — except an event that records an error value,
    /// which is exported as its message alone, because the appender's record
    /// no longer carries the name an error was recorded under — and a record
    /// that reaches the pipeline carrying a withheld attribute by key is
    /// rebuilt without it. The name `message` withholds nothing: an event's
    /// message is the record's body, not an attribute, and stays the host's
    /// to keep clean.
    ///
    /// The content switches are a second door for the same text: with
    /// [`loopctl::tracing_spans::set_turn_content_capture`] on, a turn span
    /// carries the turn's input as `input.value` beside `query`, and
    /// that key is not withheld here — the switch is the host's own opt-in.
    /// A host that wants the replies (`output.value`) but not the turn
    /// inputs adds `input.value` to this list.
    pub withheld_fields: Vec<String>,
}

impl Default for OtelConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://localhost:4318".to_string(),
            use_grpc: false,
            service_name: "loopctl".to_string(),
            sample_ratio: 1.0,
            metrics: None,
            #[cfg(feature = "logs")]
            logs: None,
            observer: None,
            registry: None,
            headers: Vec::new(),
            withheld_fields: vec![loopctl::tracing_spans::fields::QUERY.to_string()],
        }
    }
}

impl std::fmt::Debug for OtelConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut listed = f.debug_struct("OtelConfig");
        listed
            .field("endpoint", &self.endpoint)
            .field("use_grpc", &self.use_grpc)
            .field("service_name", &self.service_name)
            .field("sample_ratio", &self.sample_ratio)
            .field("metrics", &self.metrics);
        #[cfg(feature = "logs")]
        listed.field("logs", &self.logs);
        listed
            .field(
                "observer",
                &self.observer.as_ref().map(|_| "MetricsObserver"),
            )
            .field(
                "registry",
                &self.registry.as_ref().map(|_| "MetricsRegistry"),
            )
            .field(
                "headers",
                &self
                    .headers
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>(),
            )
            .field("withheld_fields", &self.withheld_fields)
            .finish()
    }
}

/// The `OTLP`/HTTP path a traces request is delivered at.
///
/// Appended to the configured endpoint by [`OtelConfig::traces_endpoint`],
/// where a signal URL given whole is re-pathed to it; the SDK appends it
/// itself only to an endpoint it resolved from the environment.
const TRACES_PATH: &str = "/v1/traces";

/// The `OTLP`/HTTP path a metrics request is delivered at.
///
/// Appended to the configured endpoint by [`OtelConfig::metrics_endpoint`],
/// the metrics twin of [`TRACES_PATH`]; gRPC takes the endpoint verbatim
/// instead, its service path belonging to the protocol.
const METRICS_PATH: &str = "/v1/metrics";

/// The `OTLP`/HTTP path a logs request is delivered at.
///
/// The logs twin of [`TRACES_PATH`]: appended by [`logs_endpoint`] to a
/// collector base, never stripped again by [`http_endpoint`]. A base that
/// ends in it is a collector mounted behind a proxy prefix that happens to
/// spell a signal path, and stays the base it was for the other signals.
#[cfg(feature = "logs")]
const LOGS_PATH: &str = "/v1/logs";

/// The URL traces are delivered to, for a collector base.
///
/// [`traces_endpoint`] and [`metrics_endpoint`] are public because a host that
/// builds its own exporter needs the same rule the exporters here apply, and
/// `opentelemetry_otlp` does not apply it for a supplied endpoint. That covers
/// the hand-composed shape a host owning its subscriber uses, and
/// `examples/jaeger.rs`.
#[must_use]
pub fn traces_endpoint(base: &str) -> String {
    http_endpoint(base, TRACES_PATH)
}

/// The URL metrics are delivered to, for a collector base —
/// [`traces_endpoint`]'s metric twin.
#[must_use]
pub fn metrics_endpoint(base: &str) -> String {
    http_endpoint(base, METRICS_PATH)
}

/// The URL logs are delivered to, for a collector base.
///
/// [`traces_endpoint`]'s logs twin, for the `logs` feature's exporter. A
/// host that builds its own logs exporter applies the same rule the one here
/// applies, since `opentelemetry_otlp` does not apply it for a supplied
/// endpoint.
#[cfg(feature = "logs")]
#[must_use]
pub fn logs_endpoint(base: &str) -> String {
    http_endpoint(base, LOGS_PATH)
}

/// Resolve the URL one signal kind is posted to from a collector base.
///
/// A collector base names a collector; each signal kind arrives at its own
/// path. The `OTLP` SDK appends that path only when it resolves the endpoint
/// from the environment or from its own built-in default — an endpoint supplied
/// programmatically is used **verbatim** (`resolve_http_endpoint` in
/// `opentelemetry_otlp`'s HTTP exporter) — so a base handed to `with_endpoint`
/// as-is posts to `/`, which a collector answers with `404`. Nothing reports it
/// at the call: spans leave through a batch processor, so the failure surfaces
/// only when the run ends and its batch flushes, and a run that looked exported
/// delivered nothing. Appending happens here, which is what lets one configured
/// endpoint keep serving both signal kinds — and they are two kinds, with two
/// paths, so no single full URL serves both.
///
/// Three shapes are honored:
///
/// * a **base** gains its signal path — `http://localhost:4318` becomes
///   `http://localhost:4318/v1/traces`;
/// * a **full signal URL** keeps its scheme, host, port, and any proxy-mounted
///   prefix, and its tail is set to the signal being resolved — so
///   `https://col/otlp/v1/traces` serves traces there and metrics at
///   `https://col/otlp/v1/metrics`, and a host that already appended the path is
///   never doubled;
/// * an **empty** base stays empty, handing resolution back to the SDK:
///   `OTEL_EXPORTER_OTLP_ENDPOINT`, or its built-in default, each with the right
///   path per signal.
///
/// Trailing slashes on the base never double the path — a base built by
/// concatenation can carry more than one, and a collector that matches the
/// request target exactly answers `//v1/traces` with the same silent 404 this
/// function exists to prevent. gRPC is not this function's business —
/// [`OtelConfig::use_grpc`] carries its service path in the protocol, so both
/// gRPC exporters take `OtelConfig::endpoint` verbatim.
fn http_endpoint(base: &str, signal_path: &str) -> String {
    if base.is_empty() {
        return String::new();
    }
    let (address, query) = match base.split_once('?') {
        Some((address, query)) => (address, Some(query)),
        None => (base, None),
    };
    let trimmed = address.trim_end_matches('/');
    let root = trimmed
        .strip_suffix(TRACES_PATH)
        .or_else(|| trimmed.strip_suffix(METRICS_PATH))
        .unwrap_or(trimmed);
    match query {
        Some(query) => format!("{root}{signal_path}?{query}"),
        None => format!("{root}{signal_path}"),
    }
}

/// Why installation failed.
///
/// Construction is once-per-process territory — `OTel` globals and the
/// global subscriber are both set-once — so every variant surfaces at
/// [`install`] or [`otel_layer`], never mid-run.
#[derive(Debug, Clone, thiserror::Error)]
pub enum OtelInstallError {
    /// A global tracer provider or default subscriber is already installed.
    ///
    /// `OTel` globals are set-once and this install claims the global
    /// subscriber along with the provider, so a second [`install`] is
    /// refused rather than replacing what the process already runs — the
    /// first installation keeps recording untouched, which
    /// `a_refused_second_install_leaves_the_first_running` pins. A host
    /// that owns its subscriber composes [`otel_layer`] into it instead.
    #[error("an OTel provider or global subscriber is already installed")]
    AlreadyInstalled,

    /// The `OTLP` exporter could not be constructed.
    ///
    /// A malformed endpoint; gRPC requested without the crate's `grpc`
    /// feature — refused rather than quietly downgraded to HTTP, because a
    /// fallback would send metrics somewhere the host never configured; or
    /// a configured header a request cannot carry — a name outside the
    /// header syntax, or a value outside visible `ASCII` (`0x20` through
    /// `0x7e`). The first two
    /// carry the SDK's own reason, the last names the header and never its
    /// value.
    #[error("OTLP exporter construction failed: {0}")]
    Exporter(String),

    /// A flush/shutdown step failed at teardown; spans may have been lost.
    ///
    /// Raised by [`ShutdownGuard::force_flush`] and
    /// [`OtelTracingLayer::shutdown`]; the providers are shut down
    /// afterwards either way, so the loss is bounded to what the failed
    /// flush still held.
    #[error("OTel teardown failed: {0}")]
    Flush(String),

    /// [`export_metrics`] was called with no metrics pipeline installed.
    ///
    /// Either [`OtelConfig::metrics`] was `None` or no install ran in
    /// this process — the meter handle is set-once, first install wins.
    #[error("no OTLP metrics pipeline is installed (set OtelConfig::metrics)")]
    NoMetricsPipeline,

    /// [`export_metrics`] was called after the pipeline was shut down.
    ///
    /// A shut-down meter provider still accepts measurements and
    /// exports none of them, and installation is once-per-process, so
    /// the handle a later call finds is the dead one — an `Ok` there
    /// would look like delivery while nothing left the process.
    /// Rebuilding the install means a new process. Only the pipeline
    /// that **owns** the installed handle marks it, so a trace-only
    /// layer or a pipeline whose meter lost the set-once race cannot
    /// end another pipeline's exports.
    #[error("the metrics pipeline was shut down; exports no longer deliver")]
    PipelineShutDown,
}

/// Flushes pending spans (and metrics) on drop.
///
/// Returned by [`install`]; dropping performs a best-effort shutdown
/// (failures print to stderr, since `Drop` cannot propagate them).
/// [`ShutdownGuard::force_flush`] is the checked flush for hosts that
/// want errors before the last batch leaves the process.
pub struct ShutdownGuard {
    /// The tracer provider this guard owns; `None` only for guards
    /// built without a trace pipeline.
    ///
    /// Drop shuts it down (flushing the batch worker first), which is
    /// the only path that ever stops the exporter threads `install`
    /// started.
    tracer_provider: Option<SdkTracerProvider>,

    /// The meter provider, present only in
    /// [`OtelMetricsMode::Pipeline`].
    ///
    /// Drop stops it after the tracer so a final metric flush lands
    /// before the process moves on. `None` in every other mode: a
    /// `SpanAttributes` install builds no reader, and a guard without one
    /// has nothing to shut down beyond the tracer.
    meter_provider: Option<SdkMeterProvider>,

    /// The logger provider, present when [`OtelConfig::logs`] is set.
    ///
    /// Drop stops it after the tracer, so the records a run emitted inside
    /// its spans are exported once those spans are on their way. The batch
    /// worker flushes what it holds on the way out, which is what delivers a
    /// run shorter than one batch interval.
    #[cfg(feature = "logs")]
    logger_provider: Option<SdkLoggerProvider>,

    /// The pipeline handle this guard's install created, when it built
    /// a meter.
    ///
    /// The handle a pipeline keeps is its own — the winner's is the
    /// process-wide slot, a loser's is an orphan — so marking it on
    /// drop can never end another pipeline's exports. A traces-only
    /// install holds `None` and marks nothing: it never owned a meter.
    meter: Option<std::sync::Arc<metrics::MeterHandle>>,
}

impl std::fmt::Debug for ShutdownGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShutdownGuard")
            .field("meter", &self.meter.as_ref().map(|_| "MeterHandle"))
            .finish_non_exhaustive()
    }
}

impl ShutdownGuard {
    /// Force an immediate flush without tearing down (cheap enough for a
    /// periodic ticker).
    ///
    /// Every installed provider is attempted, whatever an earlier one did.
    ///
    /// A failure in the tracer's flush does not skip the logger's or the
    /// meter's: a host that calls this before exit is asking for every
    /// signal's checkpoint, and one signal's refusal to drain is no reason
    /// to withhold another's. The first failure is what the caller hears,
    /// and the rest are attempted regardless.
    ///
    /// # Errors
    ///
    /// [`OtelInstallError::Flush`] for the first provider whose flush
    /// fails, after every provider has been tried.
    pub fn force_flush(&self) -> Result<(), OtelInstallError> {
        let mut first: Option<OtelInstallError> = None;
        let mut attempt = |result: OTelSdkResult| {
            if let Err(err) = result
                && first.is_none()
            {
                first = Some(OtelInstallError::Flush(err.to_string()));
            }
        };
        if let Some(provider) = &self.tracer_provider {
            attempt(provider.force_flush());
        }
        #[cfg(feature = "logs")]
        if let Some(logger) = &self.logger_provider {
            attempt(logger.force_flush());
        }
        if let Some(meter) = &self.meter_provider {
            attempt(meter.force_flush());
        }
        first.map_or(Ok(()), Err)
    }
}

impl Drop for ShutdownGuard {
    fn drop(&mut self) {
        if let Some(handle) = &self.meter {
            handle.mark_shut_down();
        }
        if let Some(provider) = &self.tracer_provider
            && let Err(err) = provider.shutdown()
        {
            eprintln!("loopctl-otel: tracer shutdown failed: {err}");
        }
        #[cfg(feature = "logs")]
        if let Some(logger) = &self.logger_provider
            && let Err(err) = logger.shutdown()
        {
            eprintln!("loopctl-otel: logger shutdown failed: {err}");
        }
        if let Some(meter) = &self.meter_provider
            && let Err(err) = meter.shutdown()
        {
            eprintln!("loopctl-otel: meter shutdown failed: {err}");
        }
    }
}

/// Install `OTLP` export into the **global default subscriber**: registry +
/// `OTel` layer + a `loopctl=debug` target filter (spans *and* engine metric
/// events must pass the filter or nothing exports).
///
/// Convenience for hosts with no subscriber of their own; hosts that own
/// one compose [`otel_layer`] instead. Returns a [`ShutdownGuard`] that
/// flushes on drop.
///
/// Installation is all-or-nothing: the single fallible step — claiming
/// the global subscriber — runs **before** any `OTel` global is
/// touched, so a rejected second install leaves the first
/// installation's providers and guard exactly as they were. Errors if
/// a global subscriber is already installed — `OTel` globals are
/// once-per-process.
///
/// # Errors
///
/// [`OtelInstallError::AlreadyInstalled`] when the global subscriber is
/// taken; [`OtelInstallError::Exporter`] when the `OTLP` exporter cannot be built.
pub fn install(config: &OtelConfig) -> Result<ShutdownGuard, OtelInstallError> {
    let stamper = stamper_for(config);
    let providers = build_providers(config)?;
    let layer = compose_layer(&providers, stamper);
    let subscriber = Registry::default()
        .with(layer)
        .with(Targets::new().with_target("loopctl", LevelFilter::DEBUG));
    tracing::subscriber::set_global_default(subscriber)
        .map_err(|_| OtelInstallError::AlreadyInstalled)?;
    opentelemetry::global::set_tracer_provider(providers.tracer.clone());
    let installed_meter = providers.meter.as_ref().map(|meter| {
        opentelemetry::global::set_meter_provider(meter.clone());
        metrics::install_meter_handle(meter.meter("loopctl"))
    });
    Ok(ShutdownGuard {
        tracer_provider: Some(providers.tracer),
        meter_provider: providers.meter,
        #[cfg(feature = "logs")]
        logger_provider: providers.logger,
        meter: installed_meter,
    })
}

/// Build the `OTel` layer for hosts that own their subscriber.
///
/// Compose it exactly like any other `tracing_subscriber::Layer`
/// (`Registry::default().with(otel_layer(&config)?)`). The layer installs
/// its own provider pair; call [`OtelTracingLayer::shutdown`] for graceful
/// teardown (a [`ShutdownGuard`] is not needed — the providers belong to
/// the layer).
///
/// # Errors
///
/// As [`install`] for the exporter-construction cases.
pub fn otel_layer(config: &OtelConfig) -> Result<OtelTracingLayer, OtelInstallError> {
    let stamper = stamper_for(config);
    let providers = build_providers(config)?;
    let installed_meter = providers
        .meter
        .as_ref()
        .map(|meter| metrics::install_meter_handle(meter.meter("loopctl")));
    let composed = OtelTracingLayer::new(
        compose_layer_inner(&providers.tracer),
        providers.tracer,
        providers.meter,
    )
    .owning_meter(installed_meter);
    #[cfg(feature = "logs")]
    let composed = match providers.logger {
        Some(logger) => composed.with_logs(logger),
        None => composed,
    }
    .withholding(providers.withheld);
    Ok(match stamper {
        Some(stamper) => composed.with_stamper(stamper),
        None => composed,
    })
}

/// Export the subsystem registry (and optionally the run rollup) to the
/// installed `OTLP` metrics pipeline.
///
/// Call from a ticker or at run end; `Pipeline` mode. Counters export as
/// deltas since the previous call, gauges as last value, histograms
/// reconstructed from the registry's bucket arrays. Returns
/// [`OtelInstallError::NoMetricsPipeline`] when
/// [`OtelConfig::metrics`] was `None`, and
/// [`OtelInstallError::PipelineShutDown`] once the pipeline's providers
/// have been shut down — installation is once-per-process, so the
/// handle a later call finds is the dead one, and an `Ok` here would
/// look like delivery while nothing left the process. The liveness
/// check and the recording share one lock with the teardown mark, and
/// the owning pipeline marks **before** its providers stop, so an
/// export cannot slip between a check and a teardown.
///
/// # Errors
///
/// [`OtelInstallError::NoMetricsPipeline`] when nothing is installed;
/// [`OtelInstallError::PipelineShutDown`] when the installed pipeline
/// was shut down.
pub fn export_metrics(
    agent: Option<&AgentMetrics>,
    registry: &MetricsRegistry,
) -> Result<(), OtelInstallError> {
    let meter = metrics::active_meter_handle().ok_or(OtelInstallError::NoMetricsPipeline)?;
    let registry_id = registry.generation();
    let mut recorded = metrics::record_registry(&meter, registry_id, &registry.snapshot());
    if let Some(agent) = agent {
        for attr in metrics::run_attributes(agent) {
            let name = attr.key.as_str().to_string();
            let value = match attr.value {
                opentelemetry::Value::I64(n) => metrics::wide_i64_to_f64(n),
                opentelemetry::Value::F64(f) => f,
                opentelemetry::Value::Bool(b) => f64::from(b),
                _ => continue,
            };
            recorded &= meter.with_gauge(&name, value);
        }
    }
    if !recorded {
        return Err(OtelInstallError::PipelineShutDown);
    }
    Ok(())
}

/// The providers one [`OtelConfig`] builds, for [`install`] and
/// [`otel_layer`].
///
/// Built together because they share one resource and one collector. They are
/// stopped together in a fixed order: the tracer first, so the spans a run
/// recorded are on their way before anything that refers to them; the logger
/// after it; the meter last, so the final metric flush lands after the spans
/// it belongs to.
struct Providers {
    /// The tracer provider every span is recorded through.
    ///
    /// Always built: a trace-only install is the least this crate exports.
    /// The layer's own shutdown stops it, first of the three.
    tracer: SdkTracerProvider,

    /// The meter provider, present only in [`OtelMetricsMode::Pipeline`].
    ///
    /// `None` in every other mode. `SpanAttributes` stamps spans and builds
    /// no reader, so there is nothing here to stop.
    meter: Option<SdkMeterProvider>,

    /// The field names the config withholds, handed to the layer so the
    /// logs bridge can drop them by name before the appender sees them.
    ///
    /// The span exporter took its own copy at build; this one is for the
    /// bridge, the only place the tracing field name still exists.
    #[cfg(feature = "logs")]
    withheld: Vec<String>,

    /// The logger provider, present when [`OtelConfig::logs`] is set.
    ///
    /// `None` keeps the behaviour the crate had before logs. No pipeline is
    /// built, and no `tracing` event leaves the process as a log record.
    #[cfg(feature = "logs")]
    logger: Option<SdkLoggerProvider>,
}

/// Build the tracer (+ optional meter and logger) providers from config.
///
/// One resource for all three, so a collector groups a run's signals under
/// one service; each pipeline is built only when its config knob asks for it.
///
/// # Errors
///
/// [`OtelInstallError::Exporter`] when any OTLP exporter cannot be
/// constructed.
fn build_providers(config: &OtelConfig) -> Result<Providers, OtelInstallError> {
    let resource = Resource::builder()
        .with_service_name(config.service_name.clone())
        .build();
    let exporter = build_span_exporter(config)?;
    let sampler = if config.sample_ratio >= 1.0 {
        Sampler::AlwaysOn
    } else {
        Sampler::ParentBased(Box::new(Sampler::TraceIdRatioBased(
            config.sample_ratio.clamp(0.0, 1.0),
        )))
    };
    let tracer_provider = SdkTracerProvider::builder()
        .with_batch_exporter(SpecExporter::new(exporter, config.withheld_fields.clone()))
        .with_sampler(sampler)
        .with_resource(resource)
        .build();
    let meter_provider = match config.metrics {
        Some(OtelMetricsMode::Pipeline) => {
            let exporter = build_metric_exporter(config)?;
            let reader = PeriodicReader::builder(exporter).build();
            Some(
                SdkMeterProvider::builder()
                    .with_reader(reader)
                    .with_resource(
                        Resource::builder()
                            .with_service_name(config.service_name.clone())
                            .build(),
                    )
                    .build(),
            )
        }
        Some(OtelMetricsMode::SpanAttributes) | None => None,
    };
    #[cfg(feature = "logs")]
    let logger = build_log_provider(config)?;
    Ok(Providers {
        tracer: tracer_provider,
        meter: meter_provider,
        #[cfg(feature = "logs")]
        logger,
        #[cfg(feature = "logs")]
        withheld: config.withheld_fields.clone(),
    })
}

/// How long the logs batch worker waits between exports.
///
/// The traces batch's interval, so the two signals leave on the same
/// cadence. A run shorter than it still delivers its records: the batch
/// worker flushes what it holds when the provider is shut down.
#[cfg(feature = "logs")]
const LOGS_BATCH_INTERVAL: Duration = Duration::from_secs(5);

/// Build the logger provider from config, when [`OtelConfig::logs`] is set.
///
/// The logs pipeline mirrors the trace one: the same resource, the same
/// headers, and the same collector base re-pathed to `/v1/logs`, over the
/// same transport. Records are batched and flushed on shutdown, so a run
/// shorter than a batch interval still delivers them.
///
/// # Errors
///
/// [`OtelInstallError::Exporter`] when the OTLP logs exporter cannot be
/// constructed.
#[cfg(feature = "logs")]
fn build_log_provider(config: &OtelConfig) -> Result<Option<SdkLoggerProvider>, OtelInstallError> {
    if config.logs.is_none() {
        return Ok(None);
    }
    let exporter = build_log_exporter(config)?;
    let batch = BatchLogProcessor::builder(exporter)
        .with_batch_config(
            BatchConfigBuilder::default()
                .with_scheduled_delay(LOGS_BATCH_INTERVAL)
                .build(),
        )
        .build();
    #[cfg(test)]
    let freed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    #[cfg(test)]
    LOGS_PROCESSOR_FREED.with(|slot| {
        *slot.borrow_mut() = Some(Arc::clone(&freed));
    });
    let processor = WithholdingLogs {
        batch,
        withheld: config.withheld_fields.clone(),
        records: record_maker(),
        #[cfg(test)]
        freed,
    };
    let provider = SdkLoggerProvider::builder()
        .with_log_processor(processor)
        .with_resource(
            Resource::builder()
                .with_service_name(config.service_name.clone())
                .build(),
        )
        .build();
    Ok(Some(provider))
}

/// A logger that makes records and exports nothing.
///
/// The processor's record constructor: a provider with no processors has no
/// worker and no share in the exporting provider, so holding its logger
/// retires nothing and retains nothing — where a logger of the exporting
/// provider would close a cycle, provider to processor to provider, that
/// never lets the batch be dropped.
#[cfg(feature = "logs")]
fn record_maker() -> opentelemetry_sdk::logs::SdkLogger {
    SdkLoggerProvider::builder()
        .build()
        .logger("loopctl-otel-record-maker")
}

#[cfg(feature = "logs")]
/// The log pipeline's second line for [`OtelConfig::withheld_fields`].
///
/// The bridge drops a withheld field from an event before the appender sees
/// it, where the field's name still exists; this processor guards the record
/// after the fact, by attribute key, for anything that reaches it carrying
/// one anyway — a record from another path, or a name the bridge could not
/// see. A record carrying one is rebuilt with every other field copied and
/// the named attributes left out, and the batch processor receives the copy;
/// a record carrying none goes through as it is. The body is never touched.
///
/// The provider hands it the batch's resource through `set_resource` before
/// boxing it, so the batch is owned here and every provider call is
/// forwarded. Filtered records are made through [`record_maker`], a logger
/// of a provider with no processors: the SDK offers no public record
/// constructor, and a logger of the exporting provider would retain it.
#[derive(Debug)]
struct WithholdingLogs {
    /// The batch processor every record, filtered or not, ends in.
    ///
    /// Owned, since the provider configures it through this processor
    /// before boxing the chain; forwarded to on every call.
    batch: BatchLogProcessor,

    /// The names withheld, matched against each attribute's key exactly as
    /// the span exporter matches them.
    ///
    /// An empty list forwards every record untouched, so a host that
    /// withholds nothing pays one `is_empty` per record and no rebuild.
    withheld: Vec<String>,

    /// The logger a filtered record is built through.
    ///
    /// Belongs to a provider with no processors, so it retains no worker
    /// and no exporting provider; a record made by it is a plain new record.
    records: opentelemetry_sdk::logs::SdkLogger,

    /// Whether this processor was dropped, for the unit test that proves
    /// the exporting provider does not retain it.
    ///
    /// Flipped by `Drop`, which runs only when the last handle to the
    /// processor goes — never, while a cycle keeps the provider alive.
    #[cfg(test)]
    freed: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(all(test, feature = "logs"))]
impl Drop for WithholdingLogs {
    fn drop(&mut self) {
        self.freed.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(all(test, feature = "logs"))]
std::thread_local! {
    /// The last built processor's drop flag, handed to the test that built it.
    ///
    /// Per thread, so tests running in parallel each read the processor
    /// their own build made; the test takes it, and a second read finds none.
    static LOGS_PROCESSOR_FREED: std::cell::RefCell<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(feature = "logs")]
impl LogProcessor for WithholdingLogs {
    fn emit(&self, data: &mut SdkLogRecord, instrumentation: &opentelemetry::InstrumentationScope) {
        let carries_withheld = data
            .attributes_iter()
            .any(|(key, _)| self.withheld.iter().any(|name| name == key.as_str()));
        if !carries_withheld {
            self.batch.emit(data, instrumentation);
            return;
        }
        let mut filtered = self.records.create_log_record();
        if let Some(name) = data.event_name() {
            filtered.set_event_name(name);
        }
        if let Some(target) = data.target() {
            filtered.set_target(target.clone());
        }
        if let Some(timestamp) = data.timestamp() {
            filtered.set_timestamp(timestamp);
        }
        if let Some(timestamp) = data.observed_timestamp() {
            filtered.set_observed_timestamp(timestamp);
        }
        if let Some(text) = data.severity_text() {
            filtered.set_severity_text(text);
        }
        if let Some(number) = data.severity_number() {
            filtered.set_severity_number(number);
        }
        if let Some(body) = data.body() {
            filtered.set_body(body.clone());
        }
        if let Some(context) = data.trace_context() {
            filtered.set_trace_context(context.trace_id, context.span_id, context.trace_flags);
        }
        filtered.add_attributes(
            data.attributes_iter()
                .filter(|(key, _)| !self.withheld.iter().any(|name| name == key.as_str()))
                .cloned(),
        );
        self.batch.emit(&mut filtered, instrumentation);
    }

    fn set_resource(&mut self, resource: &Resource) {
        self.batch.set_resource(resource);
    }

    fn force_flush(&self) -> OTelSdkResult {
        self.batch.force_flush()
    }

    fn shutdown_with_timeout(&self, timeout: std::time::Duration) -> OTelSdkResult {
        self.batch.shutdown_with_timeout(timeout)
    }
}

/// Construct the log exporter for the configured transport — the
/// logs-side twin of [`build_span_exporter`].
///
/// The same endpoint rule, the same timeout, and the same configured client
/// as the other two exporters, so a collector sees one host and not three.
///
/// # Errors
///
/// [`OtelInstallError::Exporter`] when the OTLP builder rejects the
/// endpoint, a configured header is not valid gRPC metadata, or the
/// `grpc` feature is missing while requested.
#[cfg(feature = "logs")]
fn build_log_exporter(
    config: &OtelConfig,
) -> Result<opentelemetry_otlp::LogExporter, OtelInstallError> {
    use opentelemetry_otlp::{WithExportConfig as _, WithHttpConfig as _};
    #[cfg(feature = "grpc")]
    if config.use_grpc {
        use opentelemetry_otlp::WithTonicConfig as _;
        let builder = opentelemetry_otlp::LogExporter::builder()
            .with_tonic()
            .with_endpoint(config.endpoint.clone())
            .with_timeout(Duration::from_secs(10));
        let builder = match configured_metadata(config)? {
            Some(interceptor) => builder.with_interceptor(interceptor),
            None => builder,
        };
        return builder
            .build()
            .map_err(|err| OtelInstallError::Exporter(err.to_string()));
    }
    if config.use_grpc && !cfg!(feature = "grpc") {
        return Err(OtelInstallError::Exporter(
            "gRPC transport requires the `grpc` feature".to_string(),
        ));
    }
    let builder = opentelemetry_otlp::LogExporter::builder()
        .with_http()
        .with_endpoint(logs_endpoint(&config.endpoint))
        .with_timeout(Duration::from_secs(10));
    let builder = match configured_http_client(config)? {
        Some(client) => builder.with_shared_http_client(client),
        None => builder,
    };
    builder
        .build()
        .map_err(|err| OtelInstallError::Exporter(err.to_string()))
}

/// Construct the span exporter for the configured transport.
///
/// # Errors
///
/// [`OtelInstallError::Exporter`] when the OTLP builder rejects the
/// endpoint, a configured header is not valid gRPC metadata, or the
/// `grpc` feature is missing while requested.
fn build_span_exporter(
    config: &OtelConfig,
) -> Result<opentelemetry_otlp::SpanExporter, OtelInstallError> {
    use opentelemetry_otlp::{WithExportConfig as _, WithHttpConfig as _};
    #[cfg(feature = "grpc")]
    if config.use_grpc {
        use opentelemetry_otlp::WithTonicConfig as _;
        let builder = opentelemetry_otlp::SpanExporter::builder()
            .with_tonic()
            .with_endpoint(config.endpoint.clone());
        let builder = match configured_metadata(config)? {
            Some(interceptor) => builder.with_interceptor(interceptor),
            None => builder,
        };
        return builder
            .build()
            .map_err(|err| OtelInstallError::Exporter(err.to_string()));
    }
    if config.use_grpc && !cfg!(feature = "grpc") {
        return Err(OtelInstallError::Exporter(
            "gRPC transport requires the `grpc` feature".to_string(),
        ));
    }
    let builder = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_endpoint(traces_endpoint(&config.endpoint))
        .with_timeout(Duration::from_secs(10));
    let builder = match configured_http_client(config)? {
        Some(client) => builder.with_shared_http_client(client),
        None => builder,
    };
    builder
        .build()
        .map_err(|err| OtelInstallError::Exporter(err.to_string()))
}

/// Construct the metric exporter for the configured transport — the
/// meter-side twin of [`build_span_exporter`].
///
/// The metric pipeline honors the same endpoint and transport
/// selection the span pipeline does, so a configured collector
/// receives both signal kinds; before this mirroring the metric
/// exporter silently targeted its own default endpoint over HTTP
/// whatever `OtelConfig::endpoint` and `OtelConfig::use_grpc` said.
///
/// # Errors
///
/// [`OtelInstallError::Exporter`] when the OTLP builder rejects the
/// endpoint, a configured header is not valid gRPC metadata, or the
/// `grpc` feature is missing while requested.
fn build_metric_exporter(
    config: &OtelConfig,
) -> Result<opentelemetry_otlp::MetricExporter, OtelInstallError> {
    use opentelemetry_otlp::{WithExportConfig as _, WithHttpConfig as _};
    #[cfg(feature = "grpc")]
    if config.use_grpc {
        use opentelemetry_otlp::WithTonicConfig as _;
        let builder = opentelemetry_otlp::MetricExporter::builder()
            .with_tonic()
            .with_endpoint(config.endpoint.clone())
            .with_timeout(Duration::from_secs(10));
        let builder = match configured_metadata(config)? {
            Some(interceptor) => builder.with_interceptor(interceptor),
            None => builder,
        };
        return builder
            .build()
            .map_err(|err| OtelInstallError::Exporter(err.to_string()));
    }
    if config.use_grpc && !cfg!(feature = "grpc") {
        return Err(OtelInstallError::Exporter(
            "gRPC transport requires the `grpc` feature".to_string(),
        ));
    }
    let builder = opentelemetry_otlp::MetricExporter::builder()
        .with_http()
        .with_endpoint(metrics_endpoint(&config.endpoint))
        .with_timeout(Duration::from_secs(10));
    let builder = match configured_http_client(config)? {
        Some(client) => builder.with_shared_http_client(client),
        None => builder,
    };
    builder
        .build()
        .map_err(|err| OtelInstallError::Exporter(err.to_string()))
}

/// The configured headers as both transports send them: names folded
/// without case in configuration order — so a name spelled twice, in any
/// case, is one header whose last configured value wins — and values
/// verbatim, since a tenant key like `acme%2Fwest` is the host's exact
/// string and not an encoding to undo.
///
/// # Errors
///
/// A value must be visible `ASCII` — `0x20` through `0x7e`, space through
/// tilde — decided here once for both transports: a tab is legal in a raw
/// header value, and `HeaderValue` would pass it through, but a credential
/// or tenant key carrying one is a host's mistake worth refusing rather
/// than sending. Every value is marked sensitive, so the `http` crate's own
/// `Debug` and `Display` redact it wherever a value might otherwise be
/// printed.
///
/// # Errors
///
/// [`OtelInstallError::Exporter`] for the first pair a request header
/// cannot carry; the message names the header and never its value.
fn configured_headers(
    config: &OtelConfig,
) -> Result<Vec<(HeaderName, HeaderValue)>, OtelInstallError> {
    let mut headers: Vec<(HeaderName, HeaderValue)> = Vec::with_capacity(config.headers.len());
    for (name, value) in &config.headers {
        let name = name.parse::<HeaderName>().map_err(|err| {
            OtelInstallError::Exporter(format!("header {name:?} is not a header name: {err}"))
        })?;
        if !value.bytes().all(|byte| (0x20..=0x7e).contains(&byte)) {
            return Err(OtelInstallError::Exporter(format!(
                "header {:?} has a value outside visible ASCII",
                name.as_str()
            )));
        }
        let mut value = HeaderValue::from_str(value).map_err(|err| {
            OtelInstallError::Exporter(format!(
                "header {:?} has a value a header cannot carry: {err}",
                name.as_str()
            ))
        })?;
        value.set_sensitive(true);
        match headers.iter_mut().find(|(existing, _)| *existing == name) {
            Some((_, slot)) => *slot = value,
            None => headers.push((name, value)),
        }
    }
    Ok(headers)
}

/// An [`HttpClient`] that sets the configured headers on every request
/// after the `SDK` has applied its own — the ones it read from
/// `OTEL_EXPORTER_OTLP_HEADERS` included, which it merges last when it
/// builds the exporter — so a configured pair is the pair sent and the
/// environment's non-conflicting pairs stand.
///
/// Its `Debug` listing prints the header names alone: the values are
/// credentials, and everything built from the config keeps the config's
/// discipline of never printing them.
struct ConfiguredHeaders {
    headers: Vec<(HeaderName, HeaderValue)>,
    inner: Arc<dyn HttpClient>,
}

impl std::fmt::Debug for ConfiguredHeaders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConfiguredHeaders")
            .field(
                "headers",
                &self
                    .headers
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl HttpClient for ConfiguredHeaders {
    async fn send_bytes(&self, mut request: Request<Bytes>) -> Result<Response<Bytes>, HttpError> {
        for (name, value) in &self.headers {
            request.headers_mut().insert(name.clone(), value.clone());
        }
        self.inner.send_bytes(request).await
    }
}

/// The HTTP client the exporters use when headers are configured: the
/// `SDK`'s own client shape — a blocking client, which the exporter drives
/// from its batch thread with no runtime beneath it — wrapped so the
/// configured pairs win. That client refuses to be built inside a runtime,
/// where `install` often runs, so it is built on a fresh thread, the way the
/// `SDK`'s default path builds it; its timeout is the one the builders pass,
/// which the `SDK` honors over any environment value. `None` for an empty
/// list leaves the builder on the `SDK`'s default client, exactly as before
/// the field existed.
///
/// # Errors
///
/// [`OtelInstallError::Exporter`] for a pair a header cannot carry, or when
/// the underlying client fails to build.
fn configured_http_client(
    config: &OtelConfig,
) -> Result<Option<Arc<dyn HttpClient>>, OtelInstallError> {
    let headers = configured_headers(config)?;
    if headers.is_empty() {
        return Ok(None);
    }
    let timeout = Duration::from_secs(10);
    let inner = std::thread::Builder::new()
        .spawn(move || {
            reqwest::blocking::Client::builder()
                .timeout(timeout)
                .build()
        })
        .map_err(|err| {
            OtelInstallError::Exporter(format!(
                "failed to spawn the thread that builds the HTTP client: {err}"
            ))
        })?
        .join()
        .map_err(|_| {
            OtelInstallError::Exporter("the thread building the HTTP client panicked".to_string())
        })?
        .map_err(|err| {
            OtelInstallError::Exporter(format!("failed to build the HTTP client: {err}"))
        })?;
    Ok(Some(Arc::new(ConfiguredHeaders {
        headers,
        inner: Arc::new(inner),
    })))
}

/// The configured headers as gRPC metadata, carried by an interceptor the
/// `SDK` invokes after its own metadata step — the one that appends
/// `OTEL_EXPORTER_OTLP_HEADERS` — so a configured pair is the pair sent
/// and the environment's non-conflicting pairs stand. The `SDK`'s
/// metadata setter merges the environment last, so it is not used.
///
/// # Errors
///
/// [`OtelInstallError::Exporter`] for a pair a header cannot carry, which
/// [`configured_headers`] decides once for both transports; the message
/// names the header and never its value.
#[cfg(feature = "grpc")]
fn configured_metadata(
    config: &OtelConfig,
) -> Result<Option<ConfiguredMetadata>, OtelInstallError> {
    /// The refusal for a header tonic's metadata cannot carry.
    ///
    /// [`configured_headers`] has already settled what a request header
    /// takes, so this guards the one conversion tonic adds; it names the
    /// header and never its value.
    fn refused(name: &HeaderName, err: impl std::fmt::Display) -> OtelInstallError {
        OtelInstallError::Exporter(format!(
            "header {:?} has a value gRPC cannot carry: {err}",
            name.as_str()
        ))
    }
    let headers = configured_headers(config)?;
    if headers.is_empty() {
        return Ok(None);
    }
    let mut metadata = Vec::with_capacity(headers.len());
    for (name, value) in headers {
        let mut value =
            MetadataValue::<Ascii>::try_from(value.to_str().map_err(|err| refused(&name, err))?)
                .map_err(|err| refused(&name, err))?;
        value.set_sensitive(true);
        let key = name
            .as_str()
            .parse::<AsciiMetadataKey>()
            .map_err(|err| refused(&name, err))?;
        metadata.push((key, value));
    }
    Ok(Some(ConfiguredMetadata(metadata)))
}

/// The interceptor that sets the configured metadata on every request.
///
/// tonic calls it per request, after the `SDK`'s own metadata step, so an
/// `insert` here replaces what that step appended for a configured name and
/// leaves every other pair alone. Values are marked sensitive and the
/// `Debug` listing prints the names alone — the config's discipline, kept.
#[cfg(feature = "grpc")]
#[derive(Clone)]
struct ConfiguredMetadata(Vec<(AsciiMetadataKey, MetadataValue<Ascii>)>);

#[cfg(feature = "grpc")]
impl std::fmt::Debug for ConfiguredMetadata {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(self.0.iter().map(|(name, _)| name.as_str()))
            .finish()
    }
}

#[cfg(feature = "grpc")]
impl tonic::service::Interceptor for ConfiguredMetadata {
    fn call(
        &mut self,
        mut request: tonic::Request<()>,
    ) -> Result<tonic::Request<()>, tonic::Status> {
        for (name, value) in &self.0 {
            let _replaced = request.metadata_mut().insert(name.clone(), value.clone());
        }
        Ok(request)
    }
}

/// The close-time stamp sources, when configured.
///
/// Built whenever an observer **or** a registry is configured: the
/// registry-only shape (a `SpanAttributes` host that stamps subsystem
/// series but tracks no session rollup) stamps exactly its series, so
/// valid series never wait on an observer nobody configured. The
/// registry handle and the `SpanAttributes` flag ride along exactly as
/// configured. The stamper feeds
/// [`OtelTracingLayer::with_stamper`](layer::OtelTracingLayer::with_stamper),
/// which writes the rollup at the run-end record — not the exporter,
/// whose later read of a sustained observer would fold every
/// subsequent run's numbers into this span's stamp.
fn stamper_for(config: &OtelConfig) -> Option<layer::Stamper> {
    if config.observer.is_none() && config.registry.is_none() {
        return None;
    }
    Some(layer::Stamper {
        observer: config.observer.clone(),
        registry: config.registry.clone(),
        span_attributes: matches!(config.metrics, Some(OtelMetricsMode::SpanAttributes)),
    })
}

/// The stock bridge layer, bound to `provider`'s tracer.
///
/// The bridge is the whole span path: it opens an `OTel` span per
/// `tracing` span and records span fields as attributes. Everything
/// loopctl adds — the `GenAI` rename, the status mapping, the run
/// rollup — happens downstream of it, which is why this helper stays one
/// call deep.
fn compose_layer_inner(
    provider: &SdkTracerProvider,
) -> impl tracing_subscriber::Layer<Registry> + Send + Sync {
    tracing_opentelemetry::layer().with_tracer(provider.tracer("loopctl-otel"))
}

/// Bind the stock bridge into the shipped layer shape.
///
/// [`compose_layer_inner`] builds the bridge; this pins it to the
/// provider and attaches the run-end stamper when one is configured —
/// the composition [`install`] serves its global subscriber
/// (`otel_layer` builds the same shape inline for its composable
/// return).
fn compose_layer(providers: &Providers, stamper: Option<layer::Stamper>) -> OtelTracingLayer {
    let composed = OtelTracingLayer::new(
        compose_layer_inner(&providers.tracer),
        providers.tracer.clone(),
        None,
    );
    #[cfg(feature = "logs")]
    let composed = match &providers.logger {
        Some(logger) => composed.with_logs(logger.clone()),
        None => composed,
    }
    .withholding(providers.withheld.clone());
    match stamper {
        Some(stamper) => composed.with_stamper(stamper),
        None => composed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn a_registry_only_config_still_builds_a_stamper() {
        let config = OtelConfig {
            metrics: Some(OtelMetricsMode::SpanAttributes),
            registry: Some(Arc::new(MetricsRegistry::default())),
            ..OtelConfig::default()
        };
        let stamper = stamper_for(&config).expect("registry-only configs stamp");
        assert!(stamper.observer.is_none(), "no observer was configured");
        assert!(stamper.span_attributes);

        let bare = stamper_for(&OtelConfig::default());
        assert!(bare.is_none(), "nothing to stamp, no stamper");
    }

    #[test]
    fn headers_default_to_empty_and_never_print_their_values() {
        assert!(
            OtelConfig::default().headers.is_empty(),
            "an existing program's requests stay exactly as they were"
        );
        let config = OtelConfig {
            headers: vec![
                (
                    "authorization".to_string(),
                    "Bearer collector-token".to_string(),
                ),
                ("x-tenant".to_string(), "acme".to_string()),
            ],
            ..OtelConfig::default()
        };
        let printed = format!("{config:?}");
        assert!(
            printed.contains("authorization") && printed.contains("x-tenant"),
            "the names print: {printed}"
        );
        assert!(
            !printed.contains("collector-token") && !printed.contains("acme"),
            "the values never print: {printed}"
        );
        let headers = configured_headers(&config).expect("valid pairs build");
        assert_eq!(headers.len(), 2, "every pair travels once: {headers:?}");
        assert_eq!(
            headers[0].1.as_bytes(),
            b"Bearer collector-token",
            "a pair travels by name and value"
        );
        assert!(
            headers.iter().all(|(_, value)| value.is_sensitive()),
            "every value is marked sensitive, so the http crate redacts it wherever it prints"
        );
        assert!(
            configured_headers(&OtelConfig::default())
                .expect("an empty list is fine")
                .is_empty(),
            "no headers, nothing to apply"
        );
        assert!(
            configured_http_client(&OtelConfig::default())
                .expect("an empty list is fine")
                .is_none(),
            "no headers, no client of our own — the SDK's default stands"
        );
    }

    #[test]
    fn configured_headers_fold_case_in_order_and_keep_values_verbatim() {
        let config = OtelConfig {
            headers: vec![
                ("Authorization".to_string(), "first".to_string()),
                ("authorization".to_string(), "second".to_string()),
                ("x-tenant".to_string(), "acme%2Fwest".to_string()),
            ],
            ..OtelConfig::default()
        };
        let headers = configured_headers(&config).expect("valid pairs build");
        assert_eq!(
            headers.len(),
            2,
            "a name spelled twice, in any case, is one header: {headers:?}"
        );
        let sent = |name: &str| {
            headers
                .iter()
                .find(|(existing, _)| existing.as_str() == name)
                .and_then(|(_, value)| value.to_str().ok())
        };
        assert_eq!(
            sent("authorization"),
            Some("second"),
            "the last configured value wins, in configuration order — never an unordered map's pick"
        );
        assert_eq!(
            sent("x-tenant"),
            Some("acme%2Fwest"),
            "a value is the host's exact string: nothing decodes it on the way to the wire"
        );
        let invalid = OtelConfig {
            headers: vec![("x tenant".to_string(), "acme".to_string())],
            ..OtelConfig::default()
        };
        let refused = configured_headers(&invalid)
            .expect_err("a space is outside the header name syntax")
            .to_string();
        assert!(
            refused.contains("x tenant"),
            "the refusal names the header: {refused}"
        );
        let control = OtelConfig {
            headers: vec![("x-tenant".to_string(), "acme\nsecret".to_string())],
            ..OtelConfig::default()
        };
        let refused = configured_headers(&control)
            .expect_err("a control character is outside the header value syntax")
            .to_string();
        assert!(
            refused.contains("x-tenant") && !refused.contains("secret"),
            "the refusal names the header and never the value: {refused}"
        );
        let tabbed = OtelConfig {
            headers: vec![("x-tenant".to_string(), "acme\tsecret".to_string())],
            ..OtelConfig::default()
        };
        let refused = configured_headers(&tabbed)
            .expect_err("a tab is outside visible ASCII, though a raw header value may carry it")
            .to_string();
        assert!(
            refused.contains("x-tenant") && !refused.contains("secret"),
            "the refusal names the header and never the value: {refused}"
        );
        let non_ascii = OtelConfig {
            headers: vec![("x-tenant".to_string(), "café".to_string())],
            ..OtelConfig::default()
        };
        let refused = configured_headers(&non_ascii)
            .expect_err("a header value is visible ASCII on either transport")
            .to_string();
        assert!(
            refused.contains("x-tenant") && !refused.contains("café"),
            "the refusal names the header and never the value: {refused}"
        );
    }

    /// A client that records the headers it is handed and answers with an
    /// empty `200`, in place of a collector.
    #[derive(Debug)]
    struct CapturingClient(Mutex<Option<http::HeaderMap>>);

    #[async_trait]
    impl HttpClient for CapturingClient {
        async fn send_bytes(&self, request: Request<Bytes>) -> Result<Response<Bytes>, HttpError> {
            *self.0.lock().expect("the capture is not poisoned") = Some(request.headers().clone());
            Ok(Response::builder()
                .status(200)
                .body(Bytes::new())
                .expect("an empty response builds"))
        }
    }

    #[tokio::test]
    async fn configured_headers_replace_the_environments_and_keep_its_others() {
        let config = OtelConfig {
            headers: vec![
                ("authorization".to_string(), "from-config".to_string()),
                ("x-tenant".to_string(), "acme%2Fwest".to_string()),
            ],
            ..OtelConfig::default()
        };
        let capture = Arc::new(CapturingClient(Mutex::new(None)));
        let client = ConfiguredHeaders {
            headers: configured_headers(&config).expect("valid pairs build"),
            inner: Arc::clone(&capture) as Arc<dyn HttpClient>,
        };
        let printed = format!("{client:?}");
        assert!(
            printed.contains("authorization") && printed.contains("x-tenant"),
            "the client's Debug names its headers: {printed}"
        );
        assert!(
            !printed.contains("from-config") && !printed.contains("acme%2Fwest"),
            "and never their values: {printed}"
        );
        // What the SDK's own merge leaves on the request: its defaults, the
        // environment's pairs, and — because it merges the environment last —
        // the inherited credential where a configured one should be.
        let request = Request::builder()
            .header("authorization", "from-env")
            .header("x-env-only", "kept")
            .body(Bytes::new())
            .expect("a request builds");
        client
            .send_bytes(request)
            .await
            .expect("the inner client answers");
        let sent = capture.0.lock().expect("the capture is not poisoned");
        let sent = sent.as_ref().expect("the request reached the inner client");
        let header = |name: &str| sent.get(name).and_then(|value| value.to_str().ok());
        assert_eq!(
            header("authorization"),
            Some("from-config"),
            "the configured pair replaces the inherited one"
        );
        assert_eq!(
            header("x-env-only"),
            Some("kept"),
            "a non-conflicting environment pair stands"
        );
        assert_eq!(
            header("x-tenant"),
            Some("acme%2Fwest"),
            "a value reaches the wire verbatim"
        );
    }

    #[cfg(feature = "grpc")]
    #[test]
    fn configured_metadata_replaces_the_environments_and_keeps_its_others() {
        use tonic::service::Interceptor as _;
        let config = OtelConfig {
            headers: vec![
                ("Authorization".to_string(), "first".to_string()),
                ("authorization".to_string(), "from-config".to_string()),
            ],
            ..OtelConfig::default()
        };
        let mut interceptor = configured_metadata(&config)
            .expect("valid pairs build")
            .expect("a non-empty list");
        let printed = format!("{interceptor:?}");
        assert!(
            printed.contains("authorization") && !printed.contains("from-config"),
            "the interceptor's Debug names its headers and never their values: {printed}"
        );
        assert!(
            interceptor.0.iter().all(|(_, value)| value.is_sensitive()),
            "every value is marked sensitive, so tonic redacts it wherever it prints"
        );
        let mut request = tonic::Request::new(());
        // What the SDK's metadata step leaves: the environment appended after
        // the configured pairs, so the inherited credential is the last value.
        request
            .metadata_mut()
            .append("authorization", "from-env".parse().expect("a valid value"));
        request
            .metadata_mut()
            .insert("x-env-only", "kept".parse().expect("a valid value"));
        let request = interceptor
            .call(request)
            .expect("the interceptor forwards the request");
        assert_eq!(
            request
                .metadata()
                .get("authorization")
                .and_then(|value| value.to_str().ok()),
            Some("from-config"),
            "the configured pair is the one sent"
        );
        assert_eq!(
            request.metadata().get_all("authorization").iter().count(),
            1,
            "replaced, not appended to: one value"
        );
        assert_eq!(
            request
                .metadata()
                .get("x-env-only")
                .and_then(|value| value.to_str().ok()),
            Some("kept"),
            "a non-conflicting environment pair stands"
        );
        assert!(
            configured_metadata(&OtelConfig::default())
                .expect("an empty list is fine")
                .is_none(),
            "no headers, no interceptor — the builder's defaults stand"
        );
        let refused = configured_metadata(&OtelConfig {
            headers: vec![("x-tenant".to_string(), "acme\nsecret".to_string())],
            ..OtelConfig::default()
        })
        .expect_err("a value a header cannot carry is refused before any metadata exists")
        .to_string();
        assert!(
            refused.contains("x-tenant") && !refused.contains("secret"),
            "the refusal names the header and never the value: {refused}"
        );
    }

    #[test]
    fn both_http_exporters_build_with_headers_configured() {
        let config = OtelConfig {
            headers: vec![("authorization".to_string(), "Bearer t".to_string())],
            metrics: Some(OtelMetricsMode::Pipeline),
            ..OtelConfig::default()
        };
        assert!(
            build_span_exporter(&config).is_ok(),
            "the span exporter takes the configured headers and builds"
        );
        assert!(
            build_metric_exporter(&config).is_ok(),
            "so does the metric exporter"
        );
        assert!(
            build_providers(&config).is_ok(),
            "and the pair together, through the path install builds"
        );
    }

    #[cfg(feature = "grpc")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_grpc_exporters_build_with_headers_configured() {
        // The tonic exporter connects lazily through hyper's tokio executor, so
        // building it needs a runtime the way a host's install has one.
        let config = OtelConfig {
            use_grpc: true,
            endpoint: "http://127.0.0.1:4317".to_string(),
            headers: vec![("authorization".to_string(), "Bearer t".to_string())],
            ..OtelConfig::default()
        };
        assert!(
            build_span_exporter(&config).is_ok(),
            "the tonic span exporter takes the configured metadata and builds"
        );
        assert!(
            build_metric_exporter(&config).is_ok(),
            "so does the tonic metric exporter"
        );
    }

    #[test]
    fn a_pipeline_with_an_unroutable_endpoint_fails_to_build() {
        let config = OtelConfig {
            endpoint: "::::not-a-url".to_string(),
            metrics: Some(OtelMetricsMode::Pipeline),
            ..OtelConfig::default()
        };
        assert!(
            build_metric_exporter(&config).is_err(),
            "the metric exporter must reject an unroutable endpoint instead of \
             silently building against its own default"
        );
    }

    #[test]
    fn a_collector_base_gains_each_signals_own_path() {
        let base = OtelConfig::default().endpoint;
        assert_eq!(traces_endpoint(&base), "http://localhost:4318/v1/traces");
        assert_eq!(metrics_endpoint(&base), "http://localhost:4318/v1/metrics");
        assert_ne!(
            traces_endpoint(&base),
            metrics_endpoint(&base),
            "two signal kinds cannot share one delivery path"
        );
    }

    #[test]
    fn a_full_signal_url_keeps_its_prefix_and_repaths_per_signal() {
        let mounted = "https://col.example.com/otlp/v1/traces";
        assert_eq!(traces_endpoint(mounted), mounted, "never doubled");
        assert_eq!(
            metrics_endpoint(mounted),
            "https://col.example.com/otlp/v1/metrics"
        );
        assert_eq!(
            traces_endpoint("https://col.example.com/otlp/v1/metrics"),
            "https://col.example.com/otlp/v1/traces"
        );
    }

    #[cfg(feature = "logs")]
    /// A log processor whose flush fails, standing for a collector that
    /// refuses the logs export.
    #[derive(Debug)]
    struct RefusingLogProcessor;

    #[cfg(feature = "logs")]
    impl opentelemetry_sdk::logs::LogProcessor for RefusingLogProcessor {
        fn emit(
            &self,
            _record: &mut opentelemetry_sdk::logs::SdkLogRecord,
            _scope: &opentelemetry::InstrumentationScope,
        ) {
        }

        fn force_flush(&self) -> opentelemetry_sdk::error::OTelSdkResult {
            Err(opentelemetry_sdk::error::OTelSdkError::InternalFailure(
                "the collector refused".to_string(),
            ))
        }

        fn shutdown(&self) -> opentelemetry_sdk::error::OTelSdkResult {
            Ok(())
        }
    }

    #[cfg(feature = "logs")]
    #[test]
    fn a_refusing_logger_does_not_cost_the_checked_flush_its_meter_attempt() {
        // Every installed signal is attempted whatever an earlier one did: a
        // collector that refuses the logs export costs the caller its logs
        // checkpoint and nothing else, so the meter is still flushed before
        // the caller hears of the refusal.
        use opentelemetry::metrics::MeterProvider as _;
        let exporter = opentelemetry_sdk::metrics::InMemoryMetricExporter::default();
        let meter_provider = SdkMeterProvider::builder()
            .with_reader(PeriodicReader::builder(exporter.clone()).build())
            .build();
        meter_provider
            .meter("probe")
            .u64_counter("probe.flushes")
            .build()
            .add(1, &[]);
        let guard = ShutdownGuard {
            tracer_provider: Some(SdkTracerProvider::builder().build()),
            meter_provider: Some(meter_provider),
            logger_provider: Some(
                SdkLoggerProvider::builder()
                    .with_log_processor(RefusingLogProcessor)
                    .build(),
            ),
            meter: None,
        };
        let outcome = guard.force_flush();
        assert!(
            matches!(outcome, Err(OtelInstallError::Flush(_))),
            "the logger's refusal is what the caller hears: {outcome:?}"
        );
        let finished = exporter
            .get_finished_metrics()
            .expect("the in-memory exporter reads");
        assert!(
            !finished.is_empty(),
            "and the meter was attempted all the same: its counter was exported"
        );
    }

    #[cfg(feature = "logs")]
    #[test]
    fn a_base_mounted_behind_a_logs_spelled_prefix_keeps_its_prefix() {
        // A collector behind a proxy whose mount prefix happens to end in a
        // signal path is a base, as it always was for traces and metrics:
        // the resolver strips only the suffixes it is about to re-append,
        // never the logs one, so turning logs on cannot move the other two
        // signals out of the prefix an operator configured.
        let mounted = "https://col.example.com/proxy/v1/logs";
        assert_eq!(
            traces_endpoint(mounted),
            "https://col.example.com/proxy/v1/logs/v1/traces",
            "traces stay under the configured prefix"
        );
        assert_eq!(
            metrics_endpoint(mounted),
            "https://col.example.com/proxy/v1/logs/v1/metrics",
            "and so do metrics"
        );
        assert_eq!(
            logs_endpoint(mounted),
            "https://col.example.com/proxy/v1/logs/v1/logs",
            "and logs, by the same rule: the base is the base"
        );
    }

    #[test]
    fn a_trailing_slash_does_not_double_and_an_empty_base_defers_to_the_sdk() {
        assert_eq!(
            traces_endpoint("http://localhost:4318/"),
            "http://localhost:4318/v1/traces"
        );
        assert_eq!(
            traces_endpoint("http://localhost:4318//"),
            "http://localhost:4318/v1/traces",
            "a base built by concatenation can carry two slashes"
        );
        assert_eq!(
            metrics_endpoint("http://localhost:4318/v1/metrics///"),
            "http://localhost:4318/v1/metrics",
            "slashes after an already-appended signal path go too"
        );
        assert_eq!(
            traces_endpoint(""),
            "",
            "the SDK resolves it, path included"
        );
        assert_eq!(metrics_endpoint(""), "");
    }

    /// A tool that answers with a fixed output, so a scripted run has a
    /// tool span to export.
    struct EchoTool;

    impl loopctl::tool::Tool for EchoTool {
        fn name(&self) -> &'static str {
            "echo"
        }

        fn description(&self) -> &'static str {
            "Echoes a fixed output"
        }

        fn schema(&self) -> loopctl::tool::ToolSchema {
            loopctl::tool::ToolSchema::new(
                self.name().to_string(),
                self.description().to_string(),
                serde_json::json!({"type": "object"}),
            )
        }

        fn call(
            &self,
            _input: serde_json::Value,
            _ctx: &loopctl::tool::ToolContext,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<loopctl::tool::ToolOutput, loopctl::tool::ToolError>,
                    > + Send
                    + '_,
            >,
        > {
            Box::pin(async { Ok(loopctl::tool::ToolOutput::text("done")) })
        }
    }

    /// Puts the content switches back to their defaults when a test
    /// leaves them — by return or by a failed assertion.
    struct RestoreContentSwitches;

    impl Drop for RestoreContentSwitches {
        fn drop(&mut self) {
            loopctl::tracing_spans::set_turn_content_capture(false);
            loopctl::tracing_spans::set_tool_content_capture(false);
        }
    }

    /// A tool-call turn whose call carries arguments, then the terminal
    /// reply it enables.
    fn scripted_client() -> loopctl::testing::MockApiClient {
        loopctl::testing::MockApiClient::new("test-model").with_responses(vec![
            loopctl::testing::MockResponse {
                text: "calling echo".to_string(),
                tool_call: Some(loopctl::testing::MockToolCall {
                    id: "call_1".to_string(),
                    name: "echo".to_string(),
                    input: serde_json::json!({"path": "app.log"}),
                }),
                stop_reason: "tool_use".to_string(),
            },
            loopctl::testing::MockResponse {
                text: "finished".to_string(),
                tool_call: None,
                stop_reason: "end_turn".to_string(),
            },
        ])
    }

    /// Export one scripted run through the crate's own bridge layer and
    /// its export transform to an in-memory exporter, and return the
    /// finished spans.
    ///
    /// The subscriber is the thread's default for the run alone: the
    /// bridge opens an `OTel` span per engine span and records span fields
    /// as attributes, the transform renames them as it does for a
    /// collector's exporter, and the recorder stands in for that exporter.
    /// One that refuses to hand back its spans yields none, which the
    /// caller's first assertion reports.
    async fn exported_spans_of_a_run() -> Vec<opentelemetry_sdk::trace::SpanData> {
        let exporter = opentelemetry_sdk::trace::InMemorySpanExporter::default();
        let provider = SdkTracerProvider::builder()
            .with_simple_exporter(SpecExporter::new(exporter.clone(), Vec::new()))
            .build();
        let subscriber = tracing_subscriber::registry().with(compose_layer_inner(&provider));
        let guard = tracing::subscriber::set_default(subscriber);
        let registry = loopctl::tool::ToolRegistry::new();
        registry.register(EchoTool);
        let mut agent = loopctl::engine::BareLoop::new(
            Arc::new(scripted_client()),
            registry,
            loopctl::config::SessionConfig::default().with_system_prompt("you are the span probe"),
        );
        let run = loopctl::engine::core::Loop::run(
            &mut agent,
            "span me",
            &loopctl::engine::RunConfig::default(),
        )
        .await;
        assert!(
            run.is_ok(),
            "the scripted run completes: {:?}",
            run.as_ref().err()
        );
        drop(agent);
        drop(guard);
        assert!(
            provider.force_flush().is_ok(),
            "every span reached the exporter"
        );
        let Ok(spans) = exporter.get_finished_spans() else {
            return Vec::new();
        };
        spans
    }

    /// The value of `key` on an exported span, as the wire carries it.
    fn attribute_of(span: &opentelemetry_sdk::trace::SpanData, key: &str) -> Option<String> {
        span.attributes
            .iter()
            .filter(|kv| kv.key.as_str() == key)
            .map(|kv| match &kv.value {
                opentelemetry::Value::String(text) => text.to_string(),
                other => other.to_string(),
            })
            .next()
    }

    /// The names of the exported spans, for a failure message.
    fn names_of(spans: &[opentelemetry_sdk::trace::SpanData]) -> Vec<String> {
        spans.iter().map(|span| span.name.to_string()).collect()
    }

    #[tokio::test]
    async fn the_exported_spans_carry_the_content_keys_only_under_the_switches() {
        let _restore = RestoreContentSwitches;
        loopctl::tracing_spans::set_turn_content_capture(false);
        loopctl::tracing_spans::set_tool_content_capture(false);
        let bare = exported_spans_of_a_run().await;
        assert!(
            bare.iter()
                .any(|span| span.name.starts_with("execute_tool")),
            "the run exported its tool span: {:?}",
            names_of(&bare)
        );
        for span in &bare {
            for key in [
                loopctl::tracing_spans::fields::INPUT_VALUE,
                loopctl::tracing_spans::fields::OUTPUT_VALUE,
                loopctl::tracing_spans::fields::SYSTEM_INSTRUCTIONS,
            ] {
                assert!(
                    attribute_of(span, key).is_none(),
                    "{} carries no `{key}` with the switches off",
                    span.name
                );
            }
        }

        loopctl::tracing_spans::set_turn_content_capture(true);
        loopctl::tracing_spans::set_tool_content_capture(true);
        let content = exported_spans_of_a_run().await;
        let first_turn = content.iter().find(|span| {
            span.name == "agent.turn" && attribute_of(span, "turn").as_deref() == Some("0")
        });
        assert!(
            first_turn.is_some(),
            "turn 0's span was exported: {:?}",
            names_of(&content)
        );
        let Some(first_turn) = first_turn else {
            return;
        };
        assert_eq!(
            attribute_of(first_turn, loopctl::tracing_spans::fields::INPUT_VALUE).as_deref(),
            Some("span me"),
            "the turn's input is on the wire under its own name"
        );
        assert_eq!(
            attribute_of(first_turn, loopctl::tracing_spans::fields::OUTPUT_VALUE).as_deref(),
            Some("calling echo"),
            "and so is its reply"
        );
        assert_eq!(
            attribute_of(
                first_turn,
                loopctl::tracing_spans::fields::SYSTEM_INSTRUCTIONS
            )
            .as_deref(),
            Some("you are the span probe"),
            "and the run's system instructions ride its first turn"
        );
        let tool = content
            .iter()
            .find(|span| span.name.starts_with("execute_tool"));
        assert!(
            tool.is_some(),
            "the tool span was exported: {:?}",
            names_of(&content)
        );
        let Some(tool) = tool else {
            return;
        };
        assert_eq!(
            attribute_of(tool, loopctl::tracing_spans::fields::INPUT_VALUE).as_deref(),
            Some(r#"{"path":"app.log"}"#),
            "the call's arguments are on the wire under the collector's input key"
        );
        assert_eq!(
            attribute_of(tool, loopctl::tracing_spans::fields::OUTPUT_VALUE).as_deref(),
            Some("done"),
            "and its result under the output key"
        );
        for span in &content {
            for key in [
                loopctl::tracing_spans::fields::INPUT_VALUE,
                loopctl::tracing_spans::fields::OUTPUT_VALUE,
                loopctl::tracing_spans::fields::SYSTEM_INSTRUCTIONS,
            ] {
                let times = span
                    .attributes
                    .iter()
                    .filter(|kv| kv.key.as_str() == key)
                    .count();
                assert!(
                    times <= 1,
                    "{} carries `{key}` at most once, never twice: {times}",
                    span.name
                );
            }
        }
    }
}

#[cfg(all(test, feature = "logs"))]
mod logs_provider_tests {
    use super::{LOGS_PROCESSOR_FREED, LogsExport, OtelConfig, build_log_provider};
    use std::sync::atomic::Ordering;

    #[test]
    fn dropping_the_logs_provider_frees_its_processor() {
        // The provider owns its processor; nothing inside the processor may
        // own the provider back, or the last handle drops and the batch
        // worker's home stays allocated for the life of the process — the
        // leak an `AlreadyInstalled` return path would never clean up.
        let config = OtelConfig {
            endpoint: "http://127.0.0.1:1".to_string(),
            logs: Some(LogsExport),
            ..OtelConfig::default()
        };
        let provider = build_log_provider(&config)
            .expect("the provider builds")
            .expect("logs were asked for");
        let freed = LOGS_PROCESSOR_FREED
            .with(|slot| slot.borrow_mut().take())
            .expect("the build handed over its processor's flag");
        assert!(
            !freed.load(Ordering::SeqCst),
            "the processor is alive while its provider is"
        );
        drop(provider.shutdown());
        assert!(
            !freed.load(Ordering::SeqCst),
            "a shutdown stops the batch worker and frees nothing"
        );
        drop(provider);
        assert!(
            freed.load(Ordering::SeqCst),
            "the last provider handle drops the processor: nothing inside it retains the provider"
        );
    }
}
