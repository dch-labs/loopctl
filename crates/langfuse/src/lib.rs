//! # loopctl-langfuse
//!
//! [Langfuse](https://langfuse.com) export for [loopctl](https://loopctl.rs)
//! agent loops in Langfuse's native model:
//!
//! | loopctl | Langfuse |
//! |---|---|
//! | one `agent.run` span | one **trace**, created when the run opens and updated when it closes; `session_id` grouping runs |
//! | `agent.turn` span | observation (kind `generation`) under the trace, with model and usage |
//! | `agent.tool` span | observation under the run, beside its turn (the engine dispatches tool spans from the run scope) |
//! | [`AgentMetrics`] rollup | **scores** on the trace |
//!
//! Transport is Langfuse's batched-ingest REST API (`POST
//! /api/public/ingestion`, Basic auth) with background batching, stable
//! event ids, retry-with-backoff, and a bounded flush on guard drop —
//! except on a current-thread runtime, where dropping the guard closes
//! the queue without waiting and hosts await
//! [`flush`](LangfuseGuard::flush) before the runtime stops. Cloud and
//! self-hosted differ only by `host`.
//!
//! ## Which servers this speaks
//!
//! The ingestion endpoint above is the **legacy** one: Langfuse v3, and
//! v4 deployments running a `legacy` or `dual` write mode, accept trace,
//! span, and score events on it. A v4 deployment in its default
//! `events_only` mode accepts only `score-create` — every trace and
//! span envelope is answered with a client error, retried per the
//! transport contract, and finally dropped with a warning, so a
//! default-mode server ends up storing this exporter's scores and
//! nothing else (Langfuse Cloud sunsets the legacy endpoint on
//! 2026-11-16 and moves to that shape). The client cannot detect a
//! server's write mode, so the compatibility contract lives here in the
//! docs: hosts that need traces on a v4-default server point
//! [`loopctl-otel`](https://docs.rs/loopctl-otel) at the server's `OTLP`
//! endpoint instead, with [`TraceRoute::OpenTelemetry`] set here so the
//! scores follow the trace.
//!
//! ## Privacy
//!
//! Traces are metadata-only: this crate never exports message content.
//! The engine records prompt text in exactly one place — the `query`
//! field of the turn span, which is `DEBUG`-level and therefore an
//! explicit host opt-in, and carries the assembled prompt including
//! steering injections. [`mapping::first_class`] suppresses the field
//! across the scope it is declared for — the turn span — so a run's
//! prompt reaches neither an observation's metadata nor any part of
//! the ingestion body; a `query` recorded on any other span is
//! ordinary free-form metadata. Hosts wanting `input`/`output` on the
//! trace can add them via their own ingest.
//!
//! [`loopctl-otel`](https://docs.rs/loopctl-otel) withholds the same field
//! by default: its bridge drops `query` from every span it exports unless
//! a host clears `OtelConfig::withheld_fields`, so enabling `DEBUG` for
//! the span tree ships no prompt on that route either. A host's own
//! layer that copies span fields is the host's to filter.
//!
//! ## The `OpenTelemetry` route
//!
//! Pointing [`loopctl-otel`](https://docs.rs/loopctl-otel) at
//! `{host}/api/public/otel` lands traces in Langfuse with zero code here,
//! and on a v4 server it is the route the interface shows at once. Three
//! things make it work as intended: the endpoint is re-pathed to
//! `/v1/traces` on its own; the configured headers carry the Basic auth
//! pair beside the ingestion header `x-langfuse-ingestion-version: 4`,
//! without which a `dual`-mode server stages those spans like legacy
//! events, minutes behind the interface, rather than writing them to the
//! events tables directly; and every engine span of a run carries
//! `gen_ai.conversation.id`, because the server derives the session from
//! that attribute on each observation and does not copy it down from the
//! trace — a child without it lands outside the session. The bridge
//! withholds the turn span's `query` by default, so the assembled prompt
//! stays off this route as it does here.
//!
//! A trace ingested over `OTLP` has its `OpenTelemetry` trace id, not
//! this layer's, and the batched-ingest endpoint cannot score it: a
//! `score-create` naming that id is answered `201` and then never
//! stored. So [`TraceRoute::OpenTelemetry`] hands the run to that route:
//! the layer sends no trace or observation envelope of its own, and posts
//! the run's scores one request each to the scores API, under the
//! `OpenTelemetry` trace id. It is the only route a v4 deployment in its
//! default `events_only` mode is served whole on — that mode refuses every
//! trace and span envelope from the batched endpoint.
//!
//! [`AgentMetrics`]: loopctl::metrics::AgentMetrics

#![warn(missing_docs, missing_debug_implementations)]

pub mod ingest;
pub mod layer;
pub mod mapping;
pub mod scores;

use std::env;
use std::time::Duration;

pub use layer::{LangfuseLayer, MetricsSource};

use loopctl::metrics::AgentMetrics;

use crate::ingest::IngestSink;

/// Where and how to ingest.
///
/// Five knobs cover every deployment: cloud versus self-hosted differs
/// only by `host`, and the key pair authenticates the batched-ingest
/// REST API. The `Debug` impl redacts both keys so configs are safe in
/// logs.
#[derive(Clone)]
pub struct LangfuseConfig {
    /// Base URL. Default `https://cloud.langfuse.com`; self-hosted via
    /// `LANGFUSE_HOST` or this field.
    ///
    /// A trailing slash is tolerated — the ingest path trims it at
    /// request time.
    pub host: String,

    /// Project public key (env `LANGFUSE_PUBLIC_KEY`).
    ///
    /// The Basic-auth user for every ingest request; empty by default
    /// because [`LangfuseConfig::from_env`] — not `Default` — is the
    /// path that requires it.
    pub public_key: String,

    /// Project secret key (env `LANGFUSE_SECRET_KEY`).
    ///
    /// The Basic-auth password, paired with the public key; redacted
    /// in `Debug` output.
    pub secret_key: String,

    /// Max events per ingestion POST. Default 100.
    ///
    /// Clamped into `1..=BUFFER_CAP` when the flusher starts; the
    /// shared queue tolerates several batches waiting during a slow
    /// collector.
    pub batch_size: usize,

    /// Which route carries a run's trace. Default
    /// [`TraceRoute::Ingest`].
    ///
    /// [`TraceRoute::OpenTelemetry`] needs this crate's `otel` feature:
    /// [`install`] refuses it otherwise, since without the context type
    /// to read every run would silently take the ingest route.
    pub trace_route: TraceRoute,
}

impl std::fmt::Debug for LangfuseConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LangfuseConfig")
            .field("host", &self.host)
            .field("public_key", &"[redacted]")
            .field("secret_key", &"[redacted]")
            .field("batch_size", &self.batch_size)
            .field("trace_route", &self.trace_route)
            .finish()
    }
}

impl Default for LangfuseConfig {
    fn default() -> Self {
        Self {
            host: "https://cloud.langfuse.com".to_string(),
            public_key: String::new(),
            secret_key: String::new(),
            batch_size: 100,
            trace_route: TraceRoute::Ingest,
        }
    }
}

/// How a run's trace and its observations reach Langfuse.
///
/// Chosen per install through [`LangfuseConfig::trace_route`]; the scores
/// always leave through this crate, whichever route carries the trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TraceRoute {
    /// This crate's own envelopes over the batched-ingest API.
    ///
    /// The default. The layer mints the trace id, creates the trace when
    /// the run opens and again when it closes, files every turn and tool
    /// span under it, and scores it through the same batch endpoint.
    #[default]
    Ingest,

    /// An `OpenTelemetry` exporter carries the spans; this layer sends only
    /// the scores.
    ///
    /// The run's trace is the one the exporter ingests — a
    /// `loopctl-otel` layer pointed at the server's OTLP endpoint. The
    /// stock layer sits on the registry itself, innermost, and attaches
    /// each span's context as that span is entered; this layer reads the
    /// run's trace id off the ambient context on the run span's first
    /// enter. Under that id this layer posts the run's scores, one
    /// request each, to the scores API: the batched-ingest endpoint
    /// accepts a score naming an `OpenTelemetry` trace and never stores
    /// it. No trace or observation envelope leaves on this route, so a
    /// server in v4's default `events_only` mode — which refuses those —
    /// is served whole. A run whose span is entered under no exporter —
    /// none stands behind this layer — takes the
    /// [`Ingest`](TraceRoute::Ingest) route instead, created at its
    /// close since nothing left when it opened.
    OpenTelemetry,
}

/// Missing-configuration complaint.
///
/// Raised only by [`LangfuseConfig::from_env`]; hosts that build the
/// struct literally never encounter this type.
#[derive(Debug, thiserror::Error)]
pub enum LangfuseConfigError {
    /// A required environment variable is unset or empty.
    ///
    /// Carries the variable's name so the host's log points straight
    /// at what to set; an empty string counts as missing.
    #[error("environment variable {0} is not set (required for Langfuse export)")]
    MissingEnv(&'static str),
}

impl LangfuseConfig {
    /// Read `LANGFUSE_HOST` (default cloud), `LANGFUSE_PUBLIC_KEY`, and
    /// `LANGFUSE_SECRET_KEY`. Missing or empty keys are an error for the
    /// caller to log-and-continue on — observability that fails is
    /// optional, and an empty key would otherwise ride to the server as
    /// blank Basic-auth credentials that every batch is rejected on.
    ///
    /// # Errors
    ///
    /// [`LangfuseConfigError::MissingEnv`] when either key is absent or
    /// empty (the variant's own rule: an empty string counts as
    /// missing).
    pub fn from_env() -> Result<Self, LangfuseConfigError> {
        let mut config = Self::default();
        if let Ok(host) = env::var("LANGFUSE_HOST")
            && !host.is_empty()
        {
            config.host = host;
        }
        config.public_key = env::var("LANGFUSE_PUBLIC_KEY")
            .ok()
            .filter(|key| !key.is_empty())
            .ok_or(LangfuseConfigError::MissingEnv("LANGFUSE_PUBLIC_KEY"))?;
        config.secret_key = env::var("LANGFUSE_SECRET_KEY")
            .ok()
            .filter(|key| !key.is_empty())
            .ok_or(LangfuseConfigError::MissingEnv("LANGFUSE_SECRET_KEY"))?;
        Ok(config)
    }

    /// Carry a run's trace over `route`.
    ///
    /// The builder form of the `trace_route` field, for hosts that start
    /// from [`LangfuseConfig::from_env`] and set the rest by method:
    /// `from_env()?.with_trace_route(TraceRoute::OpenTelemetry)`. A host
    /// building the struct literally sets the field.
    #[must_use]
    pub fn with_trace_route(mut self, route: TraceRoute) -> Self {
        self.trace_route = route;
        self
    }
}

/// Why installation failed.
///
/// Every variant surfaces at install time or at the manual score
/// export edge; the running pipeline never returns here — transport
/// trouble is logged and counted instead.
#[derive(Debug, thiserror::Error)]
pub enum LangfuseInstallError {
    /// `install` needs a `tokio` runtime to spawn the flusher on.
    ///
    /// The flusher is a task, not a thread: hosts without a current
    /// runtime construct one around the install call.
    #[error("no tokio runtime available on this thread (install requires one)")]
    NoRuntime,

    /// A global default subscriber is already set (`install_simple` only).
    ///
    /// `tracing` globals are set-once; hosts that already own the
    /// global compose [`LangfuseLayer`] into their subscriber instead.
    #[error("a global tracing subscriber is already installed")]
    AlreadyInstalled,

    /// Scores were exported after the guard's ingest worker had stopped.
    ///
    /// The queue is closed for good once the guard drops, so late
    /// [`LangfuseGuard::export_scores`] calls report this rather than
    /// silently discarding events.
    #[error("langfuse ingest pipeline already shut down")]
    ShutDown,

    /// The `OpenTelemetry` trace route was asked of a build without the
    /// `otel` feature.
    ///
    /// Without the context type to read off the run span every run would
    /// take the ingest route whatever the config said; refusing at
    /// install says so once, where the host configures it.
    #[error("TraceRoute::OpenTelemetry needs this crate's `otel` feature")]
    NoOpenTelemetry,
}

/// Flushes pending events on drop; also the manual score surface.
///
/// Keep one alive for the process or run that matters: dropping
/// performs the bounded (5 s) drain and then closes the queue.
/// Manual scorers call [`LangfuseGuard::export_scores`],
/// [`LangfuseGuard::flush`] drains cooperatively before a drop, and
/// [`LangfuseGuard::dropped_events`] reports queue losses.
///
/// **Runtime hazard:** `Drop` polls the drain by parking its dropping
/// thread — fine on an ordinary thread, wrong on the runtime's only
/// worker. A current-thread runtime has exactly that one worker, and a
/// multi-thread runtime built with a single worker is the same trap
/// wearing different clothes; on either, `Drop` detects the shape and
/// **closes without waiting** (a warn names the loss and the `flush`
/// remedy — parking the only worker guarantees the pending events are
/// lost, because the flusher cannot run). Hosts inside a runtime call
/// [`LangfuseGuard::flush`] (an `await`, so the flusher runs) before
/// dropping; hosts on multi-thread runtimes with workers to spare, or
/// on ordinary threads, may drop from anywhere — parking one thread
/// briefly while the rest keep the flusher alive.
#[derive(Debug)]
pub struct LangfuseGuard {
    /// The shared enqueue/shutdown handle the layer also holds.
    ///
    /// Cloned from the install-time sink, so the guard's flush and
    /// shutdown drive the same queue the layer enqueues into.
    sink: IngestSink,

    /// The route every run's trace takes; decides how manual scores leave.
    route: TraceRoute,
}

impl LangfuseGuard {
    /// Export scores for a finished run onto its trace.
    ///
    /// `trace_id` is the run's Langfuse trace id — the one this layer
    /// minted on the ingest route, the `OpenTelemetry` one on
    /// [`TraceRoute::OpenTelemetry`], where each score leaves as its own
    /// request to the scores API, exactly as the layer's own scores do.
    /// Hosts auto-scoring via [`LangfuseLayer::with_metrics_source`]
    /// never need this call.
    ///
    /// # Errors
    ///
    /// [`LangfuseInstallError::ShutDown`] when the pipeline has already
    /// closed — the guard dropped or its flusher stopped — and a score
    /// event had nowhere to go.
    pub fn export_scores(
        &self,
        trace_id: &str,
        metrics: &AgentMetrics,
    ) -> Result<(), LangfuseInstallError> {
        let events = if self.route == TraceRoute::OpenTelemetry {
            scores::score_requests(trace_id, metrics)
        } else {
            scores::score_events(trace_id, metrics)
        };
        for event in events {
            if !self.sink.try_push(event) {
                return Err(LangfuseInstallError::ShutDown);
            }
        }
        Ok(())
    }

    /// Buffer-eviction counter (events lost past the 4096 queue).
    ///
    /// Delegates to the shared sink; growth between two reads means
    /// the collector stopped draining and events dropped
    /// oldest-first.
    #[must_use]
    pub fn dropped_events(&self) -> u64 {
        self.sink.dropped_count()
    }

    /// Await the queue's drain without parking the current thread.
    ///
    /// The runtime-cooperative twin of the drop-time drain: polls
    /// every 10 ms with `await`s, so the flusher task keeps running
    /// on any runtime flavor. Call this before dropping the guard
    /// from a thread the runtime drives — `Drop`'s bounded poll loop
    /// cannot let the flusher run there (the hazard is stated on
    /// [`LangfuseGuard`]).
    ///
    /// Returns `true` when the queue emptied and no batch was in
    /// flight; `false` means the timeout elapsed with work still
    /// pending.
    pub async fn flush(&self, timeout: std::time::Duration) -> bool {
        self.sink.wait_drained(timeout).await
    }

    /// Whether parking the dropping thread would starve the flusher.
    ///
    /// `Drop` waits by parking its thread, and that only makes progress
    /// if the flusher has a worker left to run on. A current-thread
    /// runtime has exactly the one worker the drop happens on; a
    /// multi-thread runtime configured with a single worker is the same
    /// starvation wearing different clothes — the parked thread IS the
    /// flusher's only executor. Anywhere else (an ordinary thread, or a
    /// multi-thread runtime with workers to spare) the park costs a
    /// thread and the drain completes.
    fn drop_would_starve_the_flusher() -> bool {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return false;
        };
        match handle.runtime_flavor() {
            tokio::runtime::RuntimeFlavor::CurrentThread => true,
            _ => handle.metrics().num_workers() <= 1,
        }
    }
}

impl Drop for LangfuseGuard {
    fn drop(&mut self) {
        if Self::drop_would_starve_the_flusher() {
            tracing::warn!(
                target: "loopctl::langfuse",
                "guard dropped on a runtime whose only worker this drop would park: \
                 pending events cannot drain — call flush().await before dropping"
            );
            self.sink.close();
            return;
        }
        self.sink.shutdown_blocking(Duration::from_secs(5));
    }
}

/// Build the layer + guard pair from `config`.
///
/// Requires a `tokio` runtime on the current thread (the flusher spawns
/// there); composition onto the consumer's subscriber is the consumer's
/// call — `Registry::default().with(layer)`. Keep the guard alive for the
/// process/run; dropping it flushes (bounded to 5 s) and stops the worker.
///
/// # Errors
///
/// [`LangfuseInstallError::NoRuntime`] when no runtime is current, or
/// [`LangfuseInstallError::NoOpenTelemetry`] when the config names the
/// `OpenTelemetry` route on a build without the `otel` feature.
pub fn install(
    config: LangfuseConfig,
) -> Result<(LangfuseLayer, LangfuseGuard), LangfuseInstallError> {
    let runtime =
        tokio::runtime::Handle::try_current().map_err(|_| LangfuseInstallError::NoRuntime)?;
    let LangfuseConfig {
        host,
        public_key,
        secret_key,
        batch_size,
        trace_route,
    } = config;
    if trace_route == TraceRoute::OpenTelemetry && !cfg!(feature = "otel") {
        return Err(LangfuseInstallError::NoOpenTelemetry);
    }
    let sink = ingest::spawn_flusher(&host, &public_key, &secret_key, batch_size, &runtime);
    Ok((
        LangfuseLayer::new(sink.clone(), trace_route),
        LangfuseGuard {
            sink,
            route: trace_route,
        },
    ))
}

/// Convenience for hosts without a subscriber of their own: `install`
/// plus a registry subscriber with the layer and a `loopctl=debug`
/// target filter, set as the global default.
///
/// The filter is `DEBUG`, not `INFO`: every loopctl span is `DEBUG`
/// (the level contract in [`loopctl::tracing_spans`]), so a tighter
/// filter would admit only non-span events — and since the layer turns
/// *spans* into traces and observations, an `INFO` filter would leave
/// this exporter with nothing to send.
///
/// # Errors
///
/// [`LangfuseInstallError::NoRuntime`] or
/// [`LangfuseInstallError::AlreadyInstalled`].
pub fn install_simple(config: LangfuseConfig) -> Result<LangfuseGuard, LangfuseInstallError> {
    use tracing_subscriber::filter::LevelFilter;
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;

    let (layer, guard) = install(config)?;
    let subscriber = tracing_subscriber::registry::Registry::default()
        .with(layer)
        .with(
            tracing_subscriber::filter::Targets::new().with_target("loopctl", LevelFilter::DEBUG),
        );
    subscriber
        .try_init()
        .map_err(|_| LangfuseInstallError::AlreadyInstalled)?;
    Ok(guard)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::missing_panics_doc)]

    use super::*;

    #[test]
    fn empty_credentials_are_missing() {
        let env = loopctl::testing::EnvGuard::acquire(&[
            "LANGFUSE_HOST",
            "LANGFUSE_PUBLIC_KEY",
            "LANGFUSE_SECRET_KEY",
        ]);
        env.remove("LANGFUSE_HOST");
        env.set("LANGFUSE_PUBLIC_KEY", "");
        env.set("LANGFUSE_SECRET_KEY", "sk-live");
        assert!(matches!(
            LangfuseConfig::from_env(),
            Err(LangfuseConfigError::MissingEnv("LANGFUSE_PUBLIC_KEY"))
        ));
        env.set("LANGFUSE_PUBLIC_KEY", "pk-live");
        env.set("LANGFUSE_SECRET_KEY", "");
        assert!(matches!(
            LangfuseConfig::from_env(),
            Err(LangfuseConfigError::MissingEnv("LANGFUSE_SECRET_KEY"))
        ));
        env.remove("LANGFUSE_PUBLIC_KEY");
        env.remove("LANGFUSE_SECRET_KEY");
        assert!(matches!(
            LangfuseConfig::from_env(),
            Err(LangfuseConfigError::MissingEnv("LANGFUSE_PUBLIC_KEY"))
        ));
        env.set("LANGFUSE_PUBLIC_KEY", "pk-live");
        env.set("LANGFUSE_SECRET_KEY", "sk-live");
        let configured = LangfuseConfig::from_env().expect("present keys configure");
        assert_eq!(configured.public_key, "pk-live");
        assert_eq!(configured.secret_key, "sk-live");
    }

    #[cfg(not(feature = "otel"))]
    #[test]
    fn the_otel_route_is_refused_without_the_feature() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime for the install call");
        let _entered = runtime.enter();
        assert!(
            matches!(
                install(LangfuseConfig::default().with_trace_route(TraceRoute::OpenTelemetry)),
                Err(LangfuseInstallError::NoOpenTelemetry)
            ),
            "the route is refused where the host configures it, not degraded run by run"
        );
    }
}
