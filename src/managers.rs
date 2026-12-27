//! Manager bundle — capability traits and runtime infrastructure for agent loops.
//!
//! Two categories of types govern how agent loops
//! interact with their infrastructure:
//!
//! # Capability Traits
//!
//! Capability traits are composable interfaces that represent distinct
//! infrastructure concerns. Each trait describes a single ability —
//! observing lifecycle events, detecting loops, falling back to alternate
//! models, etc. The [`LoopManagers`] struct implements all capability traits,
//! providing a concrete, all-in-one infrastructure bundle.
//!
//! | Trait                    | Purpose                                          |
//! |--------------------------|--------------------------------------------------|
//! | [`Observable`]           | Emit lifecycle events to registered observers    |
//! | [`Detectable`]           | Detect repetitive loops and convergence          |
//! | [`FallbackCapable`]      | Circuit-breaker fallback to alternate models     |
//! | [`Compactable`]          | Automatic context compaction when tokens exceed  |
//! | `StreamCapable`          | Resilient streaming with retries and timeouts    |
//! | `Hookable`               | Bidirectional hooks that can block actions       |
//! | [`PipelineAware`]        | Dispatch tools through a middleware pipeline     |
//! | `HealthTrackable`        | Per-tool health tracking with circuit breakers   |
//!
//! # `LoopManagers`
//!
//! [`LoopManagers`] is the framework's default infrastructure bundle.
//! It bundles all managers, observers, hooks, and middleware into a single
//! struct that can be passed to any agent loop implementation:
//!
//! ```text
//! LoopManagers
//!   ├── ObserverHost           → Observable
//!   ├── DetectionManager       → Detectable
//!   ├── FallbackManager        → FallbackCapable
//!   ├── Option<ContextManager> → Compactable
//!   ├── Option<StreamHandler>  → StreamCapable
//!   ├── Option<HookExecutor>   → Hookable
//!   ├── Option<ToolPipeline>   → PipelineAware
//!   └── Option<ToolHealthReg>  → HealthTrackable
//! ```
//!
//! # Design Philosophy
//!
//! The trait hierarchy separates **what the managers can do** (capability
//! traits) from **how it's composed** (the `LoopManagers` struct). This
//! allows:
//!
//! - **Generic programming** — agent loops can be written against
//!   `impl Observable + Detectable` rather than a concrete type.
//! - **Testing** — swap `LoopManagers` for a stub that implements only the
//!   traits under test.
//! ```rust,ignore
//! // ignore — schematic fragment — the client/registry/config bindings are elided
//! let managers = LoopManagers::new()
//!     .with_fallback(FallbackManager::for_model("llm-70b"))
//!     .with_detection(DetectionManager::default())
//!     .with_observer(Arc::new(logging_observer));
//!
//! let agent = BareLoop::new_with_managers(client, tools, config, managers);
//! ```
//!
//! Every capability is optional. A bundle with no `.with_*()` calls still
//! works — it just has no observers, no hooks, no pipeline, etc.  This means
//! you only pay for (and configure) the infrastructure you actually use.

use std::sync::Arc;
use std::time::Duration;

use crate::ask::AskResolver;
use crate::compact::ContextManager;
use crate::compact::demote::DemotionSink;
use crate::detection::DetectionManager;
use crate::detection::{ConvergenceAction, DetectedPattern};
use crate::determinism::{Clock, IdGen, SystemClock, UuidIdGen};

use crate::fallback::FallbackManager;
#[cfg(feature = "hooks")]
use crate::hooks::HookExecutor;
use crate::middleware::ToolPipeline;
use crate::observer::{ConvergenceDetectedContext, LoopDetectedContext};
use crate::observer::{LoopObserver, ObserverHost};
#[cfg(feature = "streaming")]
use crate::stream::handler::StreamHandler;
use crate::stream::repetition::RepetitionGuardConfig;
#[cfg(feature = "tool_health")]
use crate::tool::health::ToolHealthRegistry;

pub use crate::capabilities::*;

/// The framework's default infrastructure bundle for agent loops.
///
/// `LoopManagers` bundles all the cross-cutting infrastructure an agent
/// loop needs: observers, detection, fallback, hooks, middleware pipeline,
/// and health tracking. It implements all capability traits so that agent
/// loops can be written against trait bounds rather than a concrete type.
///
/// # Construction
///
/// Use [`LoopManagers::new()`] then chain `.with_*()` methods to compose
/// only the capabilities you need:
///
/// ```
/// # use loopctl::managers::LoopManagers;
/// # use loopctl::managers::FallbackCapable;
/// use loopctl::fallback::FallbackManager;
///
/// let managers = LoopManagers::new()
///     .with_fallback(FallbackManager::for_model("llm-70b").unwrap());
/// assert_eq!(managers.fallback().active_model().unwrap().as_deref(), Some("llm-70b"));
/// ```
///
/// # Capability Traits
///
/// `LoopManagers` implements all capability traits defined in this module:
///
/// - [`Observable`] — via the internal [`ObserverHost`]
/// - [`Detectable`] — via the internal [`DetectionManager`]
/// - [`FallbackCapable`] — via the internal [`FallbackManager`]
/// - [`Compactable`] — via an optional [`ContextManager`]
/// - `StreamCapable` — via an optional `StreamHandler`
/// - `Hookable` — via an optional `HookExecutor` *(requires `hooks` feature)*
/// - [`PipelineAware`] — via an optional [`ToolPipeline`]
/// - `HealthTrackable` — via an optional `ToolHealthRegistry` *(requires `tool_health` feature)*
///
/// # Reset
///
/// Call [`reset_all`](LoopManagers::reset_all) at the start of a new
/// session to reinitialise the fallback, detection, and observer state.
/// Optional managers (compaction, hooks, pipeline, stream handler,
/// tool health) keep whatever they hold across it, as do the clock and
/// id seams — they are session infrastructure, not per-run state.
pub struct LoopManagers {
    /// Circuit breaker for API model fallback.
    ///
    /// Tracks consecutive API failures and, when the threshold is exceeded,
    /// switches to a configured backup model. Fresh on construction; call
    /// [`reset_all`](Self::reset_all) to reinitialise mid-session.
    ///
    /// The default manager carries no fallback chain: it counts and
    /// trips, and with no chain a tripped breaker fails closed — while
    /// tripped, turns answer
    /// [`FallbackExhausted`](crate::error::LoopError::FallbackExhausted)
    /// rather than serve a model the breaker just watched fail, until
    /// the recovery timeout elapses and `Recovering` probes the
    /// client's own model. A loop that never configures fallback sees
    /// that fail-closed window after `trip_threshold` consecutive
    /// failed turns (pinned by
    /// `a_never_configured_manager_fails_closed_while_tripped` for the
    /// window's opening and
    /// `a_never_configured_manager_probes_the_client_model_after_cooldown`
    /// for its closing probe).
    fallback: FallbackManager,

    /// Loop and convergence detection orchestrator.
    ///
    /// Monitors the agent's responses for repetitive patterns (identical tool
    /// calls, text convergence) and fires observer events. When thresholds
    /// are exceeded, returns an error that aborts the run.
    detection: DetectionManager,

    /// Observer host for lifecycle event fan-out.
    ///
    /// Holds the list of registered [`LoopObserver`](crate::observer::LoopObserver)
    /// instances and dispatches every lifecycle event (turn start/end, stream
    /// deltas, tool dispatch, compaction) to all of them.
    observer_host: ObserverHost,

    /// Optional middleware pipeline wrapping tool dispatch.
    ///
    /// When set, every tool call passes through the pipeline before reaching
    /// the tool itself. Middleware can modify inputs, cache results, enforce
    /// permissions, or cap output size.
    tool_pipeline: Option<ToolPipeline>,

    /// Optional context manager for automatic compaction.
    ///
    /// When set, the driver runs the context manager's compactor after the
    /// machine's compaction trigger fires, reducing the history to fit within
    /// the context window budget.
    context_manager: Option<Arc<ContextManager>>,

    /// Optional stream handler for resilient streaming.
    ///
    /// When set, wraps streaming calls with retry logic, timeout enforcement,
    /// and automatic fallback to non-streaming when the provider drops the
    /// connection mid-stream. Absent under `default = []`; requires the
    /// `streaming` feature.
    #[cfg(feature = "streaming")]
    stream_handler: Option<StreamHandler>,

    /// The streaming paths' handler when none was installed.
    ///
    /// Manager-owned, so the guard knobs the bundle carries govern
    /// the fallback too: a host that disarms or retunes
    /// [`with_repetition_guard`](Self::with_repetition_guard) without
    /// ever installing a handler still gets its configuration on the
    /// streaming path, instead of the shared armed default a
    /// handler-less loop would otherwise borrow. Never handed out
    /// mutably, and never the shared
    /// [`passthrough_default`](StreamHandler::passthrough_default) —
    /// that static stays exactly what it always was.
    #[cfg(feature = "streaming")]
    stream_fallback: StreamHandler,

    /// The repetition guard's configuration.
    ///
    /// The knobs the engine's non-streaming turn guard reads — armed
    /// with conservative defaults, adopted from an installed
    /// [`StreamHandler`] at
    /// install time, or set directly through
    /// [`with_repetition_guard`](Self::with_repetition_guard). Always
    /// compiled: the guard it configures covers the crate's default
    /// no-features build, where `TurnMode::NonStreaming` is the only
    /// turn path.
    repetition_guard: crate::stream::repetition::RepetitionGuardConfig,

    /// Optional hook executor for bidirectional lifecycle interception.
    ///
    /// When set, hooks can inspect and approve or reject actions before they
    /// execute (pre-tool, pre-compact) and observe outcomes after (post-tool,
    /// post-compact). Unlike observers, hooks can control flow.
    #[cfg(feature = "hooks")]
    hook_executor: Option<Arc<HookExecutor>>,

    /// Optional per-tool health tracker with circuit breakers.
    ///
    /// When set, records success/failure counts and latency for every tool
    /// dispatch. Tools that exceed the failure threshold have their circuit
    /// breaker opened, blocking subsequent calls until recovery.
    #[cfg(feature = "tool_health")]
    health_registry: Option<Arc<ToolHealthRegistry>>,

    /// Optional agent memory backend.
    ///
    /// When set, the engine stores a trajectory entry after each successful
    /// tool call, retrieves relevant entries before each turn to inject as
    /// context, and consolidates (prunes) the store at the end of a
    /// successful run. Persists across manager resets — memory is meant to
    /// survive a `reset_all`.
    memory: Option<Arc<dyn crate::memory::LoopMemory>>,

    /// The sink receiving messages a compaction pass removes.
    ///
    /// Always configured: the default is the no-op sink, so eviction is
    /// discard until a host installs
    /// [`MemoryDemotionSink`](crate::compact::demote::MemoryDemotionSink)
    /// or a custom sink. Persists across manager resets, like the memory
    /// backend — demoted history is meant to outlive the breaker and
    /// detection state.
    demotion_sink: Arc<dyn crate::compact::demote::DemotionSink>,

    /// The clock seam for every engine-side time read.
    ///
    /// Sessions and runs source their start instants from it, and every
    /// duration the engine reports is measured through
    /// [`elapsed_since`](crate::determinism::Clock::elapsed_since), so a
    /// pinned clock makes those artifacts reproducible. Defaults to
    /// [`SystemClock`](crate::determinism::SystemClock) — the live reads.
    /// Persists across manager resets, like the memory backend: it is
    /// session infrastructure, not per-run state.
    clock: Arc<dyn Clock>,

    /// The id seam for session and run identity.
    ///
    /// The engine mints the session id in its constructors and a run id at
    /// every `run()` call through this generator, so a seeded generator
    /// makes both reproducible. Defaults to
    /// [`UuidIdGen`](crate::determinism::UuidIdGen) — fresh v4 values,
    /// the exact pre-seam behavior. Persists across manager resets, like
    /// the memory backend.
    id_gen: Arc<dyn IdGen>,

    /// The external resolver a parked `ask` waits on.
    ///
    /// When set, a hook that asks parks the dispatch until this
    /// resolver answers or the ask deadline passes; absent, an ask
    /// denies headlessly exactly as it always has. Persists across
    /// manager resets — it is session infrastructure, like the
    /// pipeline.
    ask_resolver: Option<Arc<dyn AskResolver>>,

    /// The deadline a parked `ask` may wait.
    ///
    /// `None` (the default) parks without an engine-enforced deadline —
    /// the resolver owns its own liveness; `Some` bounds the wait, and
    /// an ask that outlives it is settled by
    /// [`ask_timeout_policy`](Self::ask_timeout_policy), which denies
    /// with the expiry verdict unless the host chose otherwise.
    ask_timeout: Option<Duration>,

    /// What a run does with an ask whose deadline passes unanswered.
    ///
    /// Carried verbatim from
    /// [`with_ask_timeout_policy`](Self::with_ask_timeout_policy) and read
    /// only at the expiry: the run refuses the call with the `AskExpired`
    /// verdict ([`Deny`](crate::engine::core::AskTimeoutPolicy::Deny), the
    /// default), refuses it as skipped and lets the turn continue
    /// ([`Skip`](crate::engine::core::AskTimeoutPolicy::Skip)), or stops
    /// with `LoopError::UserInputRequired`
    /// ([`Fail`](crate::engine::core::AskTimeoutPolicy::Fail)). An answer
    /// that arrives in time is unaffected: the policy names the timeout's
    /// outcome alone.
    ask_timeout_policy: crate::engine::core::AskTimeoutPolicy,
}

impl LoopManagers {
    /// Create a new runtime with default managers and no optional components.
    ///
    /// # Example
    ///
    /// ```
    /// # use loopctl::managers::LoopManagers;
    /// # use loopctl::managers::FallbackCapable;
    /// let managers = LoopManagers::new();
    /// assert!(managers.fallback().active_model().unwrap().is_none());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self {
            fallback: FallbackManager::default(),
            detection: DetectionManager::default(),
            observer_host: ObserverHost::new(),
            tool_pipeline: None,
            context_manager: None,
            #[cfg(feature = "streaming")]
            stream_handler: None,
            #[cfg(feature = "streaming")]
            stream_fallback: StreamHandler::passthrough(),
            repetition_guard: crate::stream::repetition::RepetitionGuardConfig::default(),
            #[cfg(feature = "hooks")]
            hook_executor: None,
            #[cfg(feature = "tool_health")]
            health_registry: None,
            memory: None,
            demotion_sink: Arc::new(crate::compact::demote::NoopDemotionSink),
            clock: Arc::new(SystemClock),
            id_gen: Arc::new(UuidIdGen),
            ask_resolver: None,
            ask_timeout: None,
            ask_timeout_policy: crate::engine::core::AskTimeoutPolicy::Deny,
        }
    }

    /// Whether the bundle is a default one: none of the seams that mark a
    /// host's choice is configured.
    ///
    /// What the default-profile wiring in [`BareLoop`](crate::engine::BareLoop)
    /// reads to decide whether a loop built over a non-`Start` machine — one
    /// resumed from a checkpoint — gets the default profile a fresh
    /// construction would: a host that configured nothing gets the
    /// default, one who brought a pipeline, hooks, observers, memory, or a
    /// health registry kept the shape they chose. The context manager does
    /// not count — every construction seeds a default one when the host
    /// brought none, so it never marks a bundle as the host's — and neither
    /// do the clock, the id generator, the fallback manager, the stream
    /// handler, the ask resolver, or the demotion sink: the default profile
    /// composes with whatever the host installed there.
    ///
    /// # Example
    ///
    /// ```
    /// # use loopctl::managers::LoopManagers;
    /// # use loopctl::observer::{LoopObserver, RunEndContext};
    /// let plain = LoopManagers::new();
    /// assert!(plain.is_default());
    /// struct Mark;
    /// impl LoopObserver for Mark {
    /// #     fn name(&self) -> &'static str { "mark" }
    /// #     fn on_run_end(&self, _ctx: &RunEndContext) {}
    /// # }
    /// let configured = LoopManagers::new().with_observer(std::sync::Arc::new(Mark));
    /// assert!(!configured.is_default(), "an observer is the host's shape");
    /// ```
    #[must_use]
    pub fn is_default(&self) -> bool {
        let default =
            self.tool_pipeline.is_none() && self.observer_host.is_empty() && self.memory.is_none();
        #[cfg(feature = "hooks")]
        let default = default && self.hook_executor.is_none();
        #[cfg(feature = "tool_health")]
        let default = default && self.health_registry.is_none();
        default
    }

    /// Replace the fallback manager with a custom instance.
    ///
    /// # Example
    ///
    /// ```
    /// # use loopctl::managers::LoopManagers;
    /// # use loopctl::managers::FallbackCapable;
    /// # use loopctl::fallback::FallbackManager;
    /// let managers = LoopManagers::new()
    ///     .with_fallback(FallbackManager::for_model("llm-70b").unwrap());
    /// assert_eq!(managers.fallback().active_model().unwrap().as_deref(), Some("llm-70b"));
    /// ```
    #[must_use]
    pub fn with_fallback(mut self, fallback: FallbackManager) -> Self {
        self.fallback = fallback;
        self
    }

    /// Replace the detection manager with a custom instance.
    ///
    /// # Example
    ///
    /// ```
    /// # use loopctl::managers::LoopManagers;
    /// # use loopctl::managers::Detectable;
    /// # use loopctl::detection::{DetectionManager, DetectionConfig};
    /// let config = DetectionConfig {
    ///     loop_threshold: 5,
    ///     ..Default::default()
    /// };
    /// let managers = LoopManagers::new()
    ///     .with_detection(DetectionManager::new_with_config(config).unwrap());
    /// assert_eq!(managers.detection().config().loop_threshold, 5);
    /// ```
    #[must_use]
    pub fn with_detection(mut self, detection: DetectionManager) -> Self {
        self.detection = detection;
        self
    }

    /// Register an observer and return `self` for chaining.
    ///
    /// Builder-style alias for [`register_observer`](Self::register_observer).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // ignore — schematic fragment — the client/registry/config bindings are elided
    /// let managers = LoopManagers::new()
    ///     .with_observer(Arc::new(logging_observer))
    ///     .with_observer(Arc::new(metrics_observer))
    /// ```
    #[must_use]
    pub fn with_observer(mut self, observer: Arc<dyn LoopObserver>) -> Self {
        self.observer_host.register(observer);
        self
    }

    /// Access the observer host directly.
    ///
    /// The observer host manages fan-out to all registered observers.
    /// Use this to fire events or inspect the registered observer list.
    pub fn observers(&self) -> &ObserverHost {
        &self.observer_host
    }

    /// Set the middleware pipeline for tool dispatch (builder-style).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // ignore — schematic fragment — the client/registry/config bindings are elided
    /// let managers = LoopManagers::new()
    ///     .with_pipeline(builder.build()?)
    /// ```
    #[must_use]
    pub fn with_pipeline(mut self, pipeline: ToolPipeline) -> Self {
        self.tool_pipeline = Some(pipeline);
        self
    }

    /// Set the tool health registry for per-tool health tracking (builder-style).
    ///
    /// When set, records success/failure counts and latency for every
    /// tool dispatch. Tools that exceed the failure threshold have their
    /// circuit breaker opened, blocking subsequent calls until recovery.
    ///
    /// *Requires `tool_health` feature.*
    #[must_use]
    #[cfg(feature = "tool_health")]
    pub fn with_health_registry(mut self, registry: Arc<ToolHealthRegistry>) -> Self {
        self.health_registry = Some(registry);
        self
    }

    /// Set the stream handler for resilient streaming (builder-style).
    ///
    /// Installing a handler also adopts its repetition-guard
    /// configuration as the managers' own — the engine's
    /// non-streaming turn guard reads the same knobs the handler's
    /// streaming abort enforces, so one configuration governs both
    /// turn paths of a run.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // ignore — schematic fragment — the client/registry/config bindings are elided
    /// let managers = LoopManagers::new()
    ///     .with_stream_handler(handler)
    /// ```
    #[must_use]
    #[cfg(feature = "streaming")]
    pub fn with_stream_handler(mut self, handler: StreamHandler) -> Self {
        self.set_stream_handler(handler);
        self
    }

    /// Set the repetition guard's configuration (builder-style).
    ///
    /// The engine's always-compiled share of the guard: the
    /// non-streaming turn path runs the detector over a completed
    /// response before it is recorded, reading these knobs. The
    /// streaming paths enforce the same guard inside the installed
    /// [`StreamHandler`], whose
    /// configuration this managers bundle adopts at install time;
    /// setting these knobs after a handler is installed restamps the
    /// handler's copy too, so the last write governs both turn paths
    /// whatever the builder order. Build without a handler and the
    /// knobs still govern the streaming path: the bundle's own
    /// passthrough-shaped fallback handler — the one
    /// [`stream_handler`](crate::capabilities::StreamCapable::stream_handler)
    /// serves — is restamped by every call, so a disarmed or retuned
    /// bundle never streams under the shared armed default.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::managers::LoopManagers;
    /// use loopctl::stream::repetition::RepetitionGuardConfig;
    ///
    /// let managers = LoopManagers::new().with_repetition_guard(
    ///     RepetitionGuardConfig {
    ///         enabled: false,
    ///         ..RepetitionGuardConfig::default()
    ///     },
    /// );
    /// assert!(!managers.repetition_guard().enabled);
    /// ```
    #[must_use]
    pub fn with_repetition_guard(mut self, config: RepetitionGuardConfig) -> Self {
        #[cfg(feature = "streaming")]
        {
            if let Some(handler) = self.stream_handler.as_mut() {
                handler.set_repetition_guard(config.clone());
            }
            self.stream_fallback.set_repetition_guard(config.clone());
        }
        self.repetition_guard = config;
        self
    }

    /// The repetition guard's configuration.
    ///
    /// The effective knobs for the engine's non-streaming turn guard —
    /// the handler's own configuration when one was installed (adopted
    /// at install time), otherwise whatever
    /// [`with_repetition_guard`](Self::with_repetition_guard) set,
    /// otherwise the armed conservative default.
    #[must_use]
    pub fn repetition_guard(&self) -> &RepetitionGuardConfig {
        &self.repetition_guard
    }

    /// Set the hook executor for bidirectional lifecycle interception (builder-style).
    ///
    /// *Requires `hooks` feature.*
    #[must_use]
    #[cfg(feature = "hooks")]
    pub fn with_hook_executor(mut self, executor: Arc<HookExecutor>) -> Self {
        self.hook_executor = Some(executor);
        self
    }

    /// Register an observer with the observer host.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // ignore — schematic fragment — references a user-defined type the fence does not define
    /// use loopctl::observer::LoopObserver;
    /// use std::sync::Arc;
    ///
    /// let mut managers = LoopManagers::new();
    /// managers.register_observer(Arc::new(MyObserver));
    /// ```
    pub fn register_observer(&mut self, observer: Arc<dyn LoopObserver>) {
        self.observer_host.register(observer);
    }

    /// Set the middleware pipeline for tool dispatch.
    ///
    /// Non-consuming variant of [`with_pipeline`](Self::with_pipeline) for
    /// cases where a `LoopManagers` is already constructed. If you are installing
    /// onto a [`BareLoop`](crate::engine::BareLoop), prefer
    /// [`BareLoop::set_pipeline`](crate::engine::BareLoop::set_pipeline), which
    /// shares the loop's tool registry with the pipeline core automatically.
    pub fn set_pipeline(&mut self, pipeline: ToolPipeline) {
        self.tool_pipeline = Some(pipeline);
    }

    /// Set the context manager for automatic compaction (builder-style).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // ignore — schematic fragment — the client/registry/config bindings are elided
    /// let managers = LoopManagers::new()
    ///     .with_context_manager(Arc::new(manager))
    /// ```
    #[must_use]
    pub fn with_context_manager(mut self, manager: Arc<ContextManager>) -> Self {
        self.context_manager = Some(manager);
        self
    }

    /// Set the context manager for automatic compaction.
    ///
    /// Non-consuming variant of [`with_context_manager`](Self::with_context_manager).
    /// The context manager's context window is synced from the session
    /// config when attached via [`BareLoop::set_context_manager`](crate::engine::BareLoop::set_context_manager).
    pub fn set_context_manager(&mut self, manager: Arc<ContextManager>) {
        self.context_manager = Some(manager);
    }

    /// Set the stream handler for resilient streaming.
    ///
    /// Non-consuming variant of [`with_stream_handler`](Self::with_stream_handler).
    /// Adopts the handler's repetition guard configuration into the
    /// bundle, exactly as the consuming variant does, so both
    /// installation APIs leave the same state behind.
    #[cfg(feature = "streaming")]
    pub fn set_stream_handler(&mut self, handler: StreamHandler) {
        self.repetition_guard = handler.repetition_config().clone();
        self.stream_handler = Some(handler);
    }

    /// Set the hook executor for bidirectional lifecycle interception.
    ///
    /// Non-consuming variant of [`with_hook_executor`](Self::with_hook_executor).
    ///
    /// *Requires `hooks` feature.*
    #[cfg(feature = "hooks")]
    pub fn set_hook_executor(&mut self, executor: Arc<HookExecutor>) {
        self.hook_executor = Some(executor);
    }

    /// Set the tool health registry for per-tool health tracking.
    ///
    /// Non-consuming variant of [`with_health_registry`](Self::with_health_registry).
    ///
    /// *Requires `tool_health` feature.*
    #[cfg(feature = "tool_health")]
    pub fn set_health_registry(&mut self, registry: Arc<ToolHealthRegistry>) {
        self.health_registry = Some(registry);
    }

    /// Set the agent memory backend (builder-style).
    ///
    /// When set, the engine stores tool-execution trajectories, retrieves
    /// relevant entries as context before each turn, and consolidates the
    /// store at the end of a successful run.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // ignore — schematic fragment — the client/registry/config bindings are elided
    /// use loopctl::memory::InMemoryStore;
    /// use std::sync::Arc;
    ///
    /// let managers = LoopManagers::new()
    ///     .with_memory(Arc::new(InMemoryStore::new()));
    /// ```
    #[must_use]
    pub fn with_memory(mut self, memory: Arc<dyn crate::memory::LoopMemory>) -> Self {
        self.memory = Some(memory);
        self
    }

    /// Set the agent memory backend.
    ///
    /// Non-consuming variant of [`with_memory`](Self::with_memory).
    pub fn set_memory(&mut self, memory: Arc<dyn crate::memory::LoopMemory>) {
        self.memory = Some(memory);
    }

    /// Borrow the memory backend, if configured.
    ///
    /// Returns `None` when no memory store is attached.
    #[must_use]
    pub fn memory(&self) -> Option<&Arc<dyn crate::memory::LoopMemory>> {
        self.memory.as_ref()
    }

    /// Set the demotion sink (builder-style).
    ///
    /// When set, every compaction pass hands the messages it removed to
    /// this sink before the compacted history replaces the old one. The
    /// default sink is a no-op — eviction is discard until a sink is
    /// configured.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // ignore — schematic fragment — the client/registry/config bindings are elided
    /// use loopctl::compact::demote::{DemotionSink, MemoryDemotionSink};
    /// use loopctl::memory::InMemoryStore;
    /// use std::sync::Arc;
    ///
    /// let memory = Arc::new(InMemoryStore::new());
    /// let managers = LoopManagers::new()
    ///     .with_demotion_sink(Arc::new(MemoryDemotionSink::new(memory)));
    /// ```
    #[must_use]
    pub fn with_demotion_sink(mut self, sink: Arc<dyn DemotionSink>) -> Self {
        self.demotion_sink = sink;
        self
    }

    /// Set the demotion sink.
    ///
    /// Non-consuming variant of
    /// [`with_demotion_sink`](Self::with_demotion_sink).
    pub fn set_demotion_sink(&mut self, sink: Arc<dyn DemotionSink>) {
        self.demotion_sink = sink;
    }

    /// Borrow the demotion sink.
    ///
    /// Always configured — the default is the no-op sink, so a loop
    /// without an explicit sink discards evicted content exactly as it
    /// did before demotion existed.
    #[must_use]
    pub fn demotion_sink(&self) -> &Arc<dyn DemotionSink> {
        &self.demotion_sink
    }

    /// Set the clock seam (builder-style).
    ///
    /// The engine sources every session/run start instant and every
    /// reported duration from this clock, so installing a pinned
    /// implementation (for example [`FixedClock`](crate::determinism::FixedClock))
    /// makes those artifacts reproducible. Install before constructing the
    /// loop — the session id is minted inside the constructors, and the
    /// session's start instant is read from the same clock at the first
    /// `run()`.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // ignore — schematic fragment — the client/registry/config bindings are elided
    /// use loopctl::determinism::FixedClock;
    /// use std::sync::Arc;
    /// use std::time::UNIX_EPOCH;
    ///
    /// let managers = LoopManagers::new()
    ///     .with_clock(Arc::new(FixedClock::new(UNIX_EPOCH)));
    /// ```
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Set the clock seam.
    ///
    /// Non-consuming variant of [`with_clock`](Self::with_clock). Note that
    /// a loop already constructed keeps reading the clock it was built
    /// with — the swap only affects loops constructed afterwards.
    pub fn set_clock(&mut self, clock: Arc<dyn Clock>) {
        self.clock = clock;
    }

    /// Borrow the clock seam.
    ///
    /// Always configured — the default is
    /// [`SystemClock`], the live reads, so
    /// a loop without an explicit clock behaves exactly as the engine
    /// always has.
    #[must_use]
    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.clock
    }

    /// Set the id seam (builder-style).
    ///
    /// The engine mints the session id in its constructors and a run id at
    /// every `run()` call through this generator, so installing a seeded
    /// implementation (for example
    /// [`SeededIdGen`](crate::determinism::SeededIdGen)) makes both
    /// reproducible across engines built from the same seed. Install before
    /// constructing the loop — the session id is minted inside the
    /// constructors.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // ignore — schematic fragment — the client/registry/config bindings are elided
    /// use loopctl::determinism::SeededIdGen;
    /// use std::sync::Arc;
    ///
    /// let managers = LoopManagers::new()
    ///     .with_id_gen(Arc::new(SeededIdGen::new(42)));
    /// ```
    #[must_use]
    pub fn with_id_gen(mut self, id_gen: Arc<dyn IdGen>) -> Self {
        self.id_gen = id_gen;
        self
    }

    /// Set the id seam.
    ///
    /// Non-consuming variant of [`with_id_gen`](Self::with_id_gen). Note
    /// that a loop already constructed keeps the id generator it was built
    /// with — the swap only affects loops constructed afterwards.
    pub fn set_id_gen(&mut self, id_gen: Arc<dyn IdGen>) {
        self.id_gen = id_gen;
    }

    /// Borrow the id seam.
    ///
    /// Always configured — the default is
    /// [`UuidIdGen`], fresh v4 values, so a
    /// loop without an explicit generator mints ids exactly as the engine
    /// always has.
    #[must_use]
    pub fn id_gen(&self) -> &Arc<dyn IdGen> {
        &self.id_gen
    }

    /// Set the resolver parked asks wait on (builder-style).
    ///
    /// With a resolver installed, a hook's `ask` parks the dispatch
    /// until the resolver answers — the external-approver channel. Pair
    /// with [`with_ask_timeout`](Self::with_ask_timeout) to bound how
    /// long a run may wait.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // ignore — schematic fragment — the client/registry/config bindings are elided
    /// use loopctl::ask::{ApprovalChannel, AskResolution};
    /// use loopctl::managers::LoopManagers;
    ///
    /// let (resolver, mut approver) = ApprovalChannel::pair(8);
    /// let managers = LoopManagers::new()
    ///     .with_ask_resolver(resolver)
    ///     .with_ask_timeout(std::time::Duration::from_secs(120));
    /// ```
    #[must_use]
    pub fn with_ask_resolver(mut self, resolver: Arc<dyn AskResolver>) -> Self {
        self.ask_resolver = Some(resolver);
        self
    }

    /// Set the resolver parked asks wait on.
    ///
    /// Non-consuming variant of [`with_ask_resolver`](Self::with_ask_resolver).
    pub fn set_ask_resolver(&mut self, resolver: Arc<dyn AskResolver>) {
        self.ask_resolver = Some(resolver);
    }

    /// Borrow the ask resolver, if configured.
    ///
    /// `None` when no external approver is installed — asks then deny
    /// headlessly, the engine's default posture.
    #[must_use]
    pub fn ask_resolver(&self) -> Option<&Arc<dyn AskResolver>> {
        self.ask_resolver.as_ref()
    }

    /// Set the deadline a parked ask may wait (builder-style).
    ///
    /// `None` (the default) parks without an engine-enforced deadline;
    /// `Some` bounds the wait, and an ask that outlives it denies with
    /// the expiry verdict.
    #[must_use]
    pub fn with_ask_timeout(mut self, timeout: Duration) -> Self {
        self.ask_timeout = Some(timeout);
        self
    }

    /// Borrow the ask deadline, if configured.
    ///
    /// `None` when the resolver owns its own liveness; `Some` when the
    /// engine bounds the park.
    #[must_use]
    pub fn ask_timeout(&self) -> Option<Duration> {
        self.ask_timeout
    }

    /// Set what a run does with an ask whose deadline passes unanswered
    /// (builder-style).
    ///
    /// [`Deny`](crate::engine::core::AskTimeoutPolicy::Deny) — the default
    /// — refuses the call with the expiry verdict the engine has always
    /// emitted; [`Skip`](crate::engine::core::AskTimeoutPolicy::Skip)
    /// refuses it as skipped instead, so the turn carries on with the
    /// model's next step; [`Fail`](crate::engine::core::AskTimeoutPolicy::Fail)
    /// stops the run with
    /// `LoopError::UserInputRequired`,
    /// for a host whose run cannot proceed without the answer. Read only at
    /// an expiry, and only when [`with_ask_timeout`](Self::with_ask_timeout)
    /// bounds the park.
    #[must_use]
    pub fn with_ask_timeout_policy(
        mut self,
        policy: crate::engine::core::AskTimeoutPolicy,
    ) -> Self {
        self.ask_timeout_policy = policy;
        self
    }

    /// Borrow the policy an expired ask is settled by.
    ///
    /// [`Deny`](crate::engine::core::AskTimeoutPolicy::Deny) unless the host
    /// set another; the value is the same one the expiry arm reads, so a
    /// host can report what its run would do without restating it.
    #[must_use]
    pub fn ask_timeout_policy(&self) -> crate::engine::core::AskTimeoutPolicy {
        self.ask_timeout_policy
    }

    /// Reset the fallback, detection, and observer managers to their
    /// initial state.
    ///
    /// Clears the fallback circuit breaker, loop/convergence detection
    /// history, and per-observer accumulators. The compaction manager,
    /// hook executor, tool pipeline, stream handler, tool-health
    /// registry, memory store, ask resolver, and demotion sink keep
    /// whatever they hold. Call this
    /// when you want a clean slate mid-session — for example after a
    /// provider outage resolves (so the circuit breaker does not stay
    /// tripped) or when switching to an unrelated task (so stale
    /// detection history does not skew the next run). The engine does
    /// not call this automatically; manager state persists across
    /// `run()` calls within a session.
    ///
    /// # Example
    ///
    /// ```
    /// # use loopctl::managers::LoopManagers;
    /// let managers = LoopManagers::new();
    /// // ... after several runs ...
    /// managers.reset_all().unwrap();
    /// // Breaker, detection, and observer state are back to initial;
    /// // the optional managers keep theirs
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`LockPoisoned`](crate::error::LoopError::LockPoisoned)
    /// when the fallback or detection state lock is poisoned.
    pub fn reset_all(&self) -> Result<(), crate::error::LoopError> {
        self.fallback.reset()?;
        self.detection.reset()?;
        self.observer_host.reset_all();
        Ok(())
    }

    /// Fire tracing log lines and observer events for a detected pattern.
    ///
    /// Called by the agent loop after each response or tool operation is
    /// recorded with the [`DetectionManager`]. Does **not** decide whether
    /// to abort — that is the engine's job.
    pub fn notify_detected_pattern(
        &self,
        pattern: &crate::detection::DetectedPattern,
        turn: usize,
    ) {
        match pattern {
            DetectedPattern::NoPattern => {}

            DetectedPattern::LoopDetected {
                repetitions,
                pattern_description,
            } => {
                tracing::warn!(
                    repetitions,
                    pattern = %pattern_description,
                    turn,
                    "loop detected"
                );

                self.observer_host.on_loop_detected(&LoopDetectedContext {
                    pattern: pattern_description.clone(),
                    repetitions: *repetitions,
                });
            }

            DetectedPattern::ConvergenceDetected {
                similarity,
                consecutive_count,
            } => {
                tracing::warn!(similarity, consecutive_count, turn, "convergence detected");
                let action = self.detection.config().on_converge;
                let action_str = match action {
                    ConvergenceAction::Stop => "stop",
                    ConvergenceAction::Warn => "warn",
                    ConvergenceAction::Compact => "compact",
                    ConvergenceAction::AskUser => "ask_user",
                    ConvergenceAction::SwitchPhase => "switch_phase",
                };

                self.observer_host
                    .on_convergence_detected(&ConvergenceDetectedContext {
                        action: action_str.to_string(),
                    });
            }
        }
    }
}

impl Default for LoopManagers {
    /// Produce a [`LoopManagers`] with default managers and no optional components.
    ///
    /// Equivalent to [`LoopManagers::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl crate::capabilities::Observable for LoopManagers {
    fn observers(&self) -> &ObserverHost {
        &self.observer_host
    }
}

impl crate::capabilities::Detectable for LoopManagers {
    fn detection(&self) -> &DetectionManager {
        &self.detection
    }
}

impl crate::capabilities::FallbackCapable for LoopManagers {
    fn fallback(&self) -> &FallbackManager {
        &self.fallback
    }
}

impl crate::capabilities::Compactable for LoopManagers {
    fn context_manager(&self) -> Option<&Arc<ContextManager>> {
        self.context_manager.as_ref()
    }
}

impl crate::capabilities::RememberCapable for LoopManagers {
    fn memory(&self) -> Option<&Arc<dyn crate::memory::LoopMemory>> {
        self.memory.as_ref()
    }
}

#[cfg(feature = "streaming")]
impl crate::capabilities::StreamCapable for LoopManagers {
    fn stream_handler(&self) -> &StreamHandler {
        self.stream_handler
            .as_ref()
            .unwrap_or(&self.stream_fallback)
    }
}

#[cfg(feature = "hooks")]
impl crate::capabilities::Hookable for LoopManagers {
    fn hook_executor(&self) -> Option<&HookExecutor> {
        self.hook_executor.as_deref()
    }
}

impl crate::capabilities::PipelineAware for LoopManagers {
    fn pipeline(&self) -> Option<&ToolPipeline> {
        self.tool_pipeline.as_ref()
    }
}

#[cfg(feature = "tool_health")]
impl crate::capabilities::HealthTrackable for LoopManagers {
    fn health_registry(&self) -> Option<&ToolHealthRegistry> {
        self.health_registry.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detection::{DetectedPattern, DetectionManager};

    /// A sink that counts deliveries — distinguishes the configured
    /// sink from the default no-op, which cannot.
    struct TallySink {
        deliveries: Arc<std::sync::Mutex<usize>>,
    }

    impl crate::compact::demote::DemotionSink for TallySink {
        fn demote<'a>(
            &'a self,
            _evicted: &'a [crate::message::Message],
            _meta: crate::compact::demote::DemotionContext,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<(), crate::error::LoopError>> + Send + 'a>,
        > {
            let deliveries = Arc::clone(&self.deliveries);
            Box::pin(async move {
                let mut count = deliveries
                    .lock()
                    .map_err(crate::error::from_poison("tally"))?;
                *count = count.saturating_add(1);
                Ok(())
            })
        }
    }

    #[tokio::test]
    async fn with_demotion_sink_installs_the_configured_sink() {
        let deliveries = Arc::new(std::sync::Mutex::new(0usize));
        let managers = LoopManagers::new().with_demotion_sink(Arc::new(TallySink {
            deliveries: Arc::clone(&deliveries),
        })
            as Arc<dyn crate::compact::demote::DemotionSink>);
        let meta = crate::compact::demote::DemotionContext {
            reason: crate::compact::CompactReason::Manual,
            turn: 0,
            session_id: uuid::Uuid::new_v4(),
        };
        managers
            .demotion_sink()
            .demote(&[crate::message::Message::user("gone")], meta)
            .await
            .expect("the builder-installed sink accepts the delivery");
        assert_eq!(
            *deliveries.lock().expect("tally lock"),
            1,
            "the delivery reached the builder-configured sink, not a default"
        );
        let defaulted = LoopManagers::new();
        assert!(
            defaulted.demotion_sink().demote(&[], meta).await.is_ok(),
            "the default sink is the no-op and accepts every delivery"
        );
    }

    #[tokio::test]
    async fn reset_all_keeps_the_demotion_sink_and_set_replaces_it() {
        let sink: Arc<dyn crate::compact::demote::DemotionSink> =
            Arc::new(crate::compact::demote::NoopDemotionSink);
        let mut managers = LoopManagers::new().with_demotion_sink(Arc::clone(&sink));
        managers.reset_all().expect("reset succeeds");
        assert!(
            Arc::ptr_eq(managers.demotion_sink(), &sink),
            "the sink survives a manager reset like the memory backend"
        );
        let replacement: Arc<dyn crate::compact::demote::DemotionSink> =
            Arc::new(crate::compact::demote::NoopDemotionSink);
        managers.set_demotion_sink(Arc::clone(&replacement));
        assert!(
            Arc::ptr_eq(managers.demotion_sink(), &replacement),
            "set_demotion_sink replaces the configured sink"
        );
    }

    #[test]
    fn seams_install_via_builders_and_survive_reset_all() {
        let clock: Arc<dyn Clock> = Arc::new(crate::determinism::FixedClock::new(
            std::time::SystemTime::UNIX_EPOCH,
        ));
        let id_gen: Arc<dyn IdGen> = Arc::new(crate::determinism::SeededIdGen::new(9));
        let managers = LoopManagers::new()
            .with_clock(Arc::clone(&clock))
            .with_id_gen(Arc::clone(&id_gen));
        assert!(
            Arc::ptr_eq(managers.clock(), &clock),
            "with_clock installs the seam the accessor returns"
        );
        assert!(
            Arc::ptr_eq(managers.id_gen(), &id_gen),
            "with_id_gen installs the seam the accessor returns"
        );

        managers.reset_all().expect("reset succeeds");
        assert!(
            Arc::ptr_eq(managers.clock(), &clock),
            "the clock seam survives a manager reset — session infrastructure, not per-run state"
        );
        assert!(
            Arc::ptr_eq(managers.id_gen(), &id_gen),
            "the id seam survives a manager reset like the memory backend"
        );
    }

    #[test]
    fn reset_all_clears_a_tripped_breaker_and_dirty_detection() {
        use crate::detection::DetectedPattern;
        use crate::fallback::{FailureKind, FallbackConfig, FallbackState};

        let fallback = FallbackManager::for_model("primary")
            .unwrap()
            .with_config(FallbackConfig {
                trip_threshold: 1,
                recovery_successes_needed: 1,
                ..FallbackConfig::default()
            });
        let managers = LoopManagers::new().with_fallback(fallback).with_detection(
            crate::detection::DetectionManager::new().expect("valid detection config"),
        );

        assert!(
            managers
                .fallback()
                .record_failure(FailureKind::Transient)
                .unwrap(),
            "precondition: the breaker trips"
        );
        let mut last_pattern = DetectedPattern::NoPattern;
        for _ in 0..8 {
            last_pattern = managers.detection().record_tool_call("grep", 7).unwrap();
        }
        assert!(
            matches!(last_pattern, DetectedPattern::LoopDetected { .. }),
            "precondition: repeated identical calls raised a loop pattern \
             (default loop_threshold is 3)"
        );

        managers.reset_all().unwrap();

        assert_eq!(
            managers.fallback().state().unwrap(),
            FallbackState::Primary,
            "reset_all clears a tripped breaker"
        );
        assert_eq!(
            managers.fallback().consecutive_failures().unwrap(),
            0,
            "and the failure counter with it"
        );
        assert!(
            !matches!(
                managers.detection().record_tool_call("grep", 7).unwrap(),
                DetectedPattern::LoopDetected { .. }
            ),
            "the loop detector starts from scratch after reset — the same \
             call that contributed to a warned pattern reads as fresh"
        );
    }

    #[test]
    fn test_runtime_default() {
        let managers = LoopManagers::default();
        assert!(managers.fallback().active_model().unwrap().is_none());
    }

    #[test]
    fn test_runtime_with_custom_fallback() {
        let fallback = FallbackManager::for_model("my-model").unwrap();
        let managers = LoopManagers::new().with_fallback(fallback);
        assert_eq!(
            managers.fallback().active_model().unwrap().as_deref(),
            Some("my-model")
        );
    }

    #[test]
    fn test_reset_all() {
        let managers = LoopManagers::new();
        managers.reset_all().unwrap();
    }

    #[test]
    fn test_runtime_contains_detection_manager() {
        let managers = LoopManagers::new();
        assert_eq!(managers.detection().config().loop_threshold, 3);
        assert_eq!(managers.detection().config().stop_threshold, 10);
    }

    #[test]
    fn test_runtime_with_custom_detection() {
        use crate::detection::DetectionConfig;

        let config = DetectionConfig {
            loop_threshold: 7,
            stop_threshold: 20,
            ..Default::default()
        };
        let detection = DetectionManager::new_with_config(config).unwrap();
        let managers = LoopManagers::new().with_detection(detection);
        assert_eq!(managers.detection().config().loop_threshold, 7);
        assert_eq!(managers.detection().config().stop_threshold, 20);
        assert!(managers.fallback().active_model().unwrap().is_none());
    }

    #[test]
    fn test_reset_all_clears_detection() {
        let managers = LoopManagers::new();
        managers
            .detection()
            .record_tool_call("Read", 12345)
            .unwrap();
        managers.reset_all().unwrap();
        let pattern = managers.detection().record_tool_call("Read", 12345);
        assert!(matches!(pattern, Ok(DetectedPattern::NoPattern)));
    }

    #[test]
    fn test_capability_traits_are_object_safe() {
        fn _assert_observable(_: &dyn Observable) {}
        fn _assert_detectable(_: &dyn Detectable) {}
        fn _assert_fallback(_: &dyn FallbackCapable) {}
        fn _assert_pipeline(_: &dyn PipelineAware) {}
        fn _assert_compactable(_: &dyn Compactable) {}
        #[cfg(feature = "streaming")]
        fn _assert_stream_capable(_: &dyn StreamCapable) {}

        let managers = LoopManagers::new();
        _assert_observable(&managers);
        _assert_detectable(&managers);
        _assert_fallback(&managers);
        _assert_pipeline(&managers);
        _assert_compactable(&managers);
        #[cfg(feature = "streaming")]
        _assert_stream_capable(&managers);
    }

    #[test]
    fn test_pipeline_defaults_to_none() {
        let managers = LoopManagers::new();
        assert!(managers.pipeline().is_none());
    }

    #[test]
    fn test_observers_accessible_via_trait() {
        let managers = LoopManagers::new();
        let _: &ObserverHost = managers.observers();
    }

    #[test]
    fn test_context_manager_defaults_to_none() {
        let managers = LoopManagers::new();
        assert!(managers.context_manager().is_none());
    }

    #[test]
    #[cfg(feature = "streaming")]
    fn test_stream_handler_defaults_to_passthrough() {
        let managers = LoopManagers::new();
        let handler = managers.stream_handler();
        assert_eq!(
            handler.timeout_config().total_stream_timeout,
            std::time::Duration::MAX
        );
    }

    #[test]
    fn test_set_pipeline_returns_some() {
        use crate::middleware::ToolPipeline;
        use crate::tool::ToolRegistry;
        use std::sync::Arc;

        let registry = Arc::new(ToolRegistry::new());
        let pipeline = ToolPipeline::new(registry);
        let mut managers = LoopManagers::new();
        assert!(managers.pipeline().is_none());
        managers.set_pipeline(pipeline);
        assert!(managers.pipeline().is_some());
    }

    #[test]
    fn test_set_context_manager_returns_some() {
        use crate::compact::{ContextManager, TruncatingCompactor};

        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor));
        let mut managers = LoopManagers::new();
        assert!(managers.context_manager().is_none());
        managers.set_context_manager(Arc::new(manager));
        assert!(managers.context_manager().is_some());
    }

    #[test]
    #[cfg(feature = "streaming")]
    fn test_set_stream_handler_overrides_passthrough() {
        use crate::stream::handler::StreamHandler;

        let handler = StreamHandler::new();
        let mut managers = LoopManagers::new();
        assert_eq!(
            managers
                .stream_handler()
                .timeout_config()
                .total_stream_timeout,
            std::time::Duration::MAX
        );
        managers.set_stream_handler(handler);
        assert_eq!(
            managers
                .stream_handler()
                .timeout_config()
                .total_stream_timeout,
            std::time::Duration::from_mins(5)
        );
    }

    #[test]
    fn test_register_observer_increments_count() {
        use crate::observer::LoopObserver;
        use std::sync::Arc;

        struct NopObserver;
        impl LoopObserver for NopObserver {
            fn name(&self) -> &'static str {
                "NopObserver"
            }
        }

        let mut managers = LoopManagers::new();
        assert!(managers.observers().is_empty());
        managers.register_observer(Arc::new(NopObserver));
        assert_eq!(managers.observers().len(), 1);
        managers.register_observer(Arc::new(NopObserver));
        assert_eq!(managers.observers().len(), 2);
    }

    #[test]
    fn test_reset_all_clears_fallback() {
        let managers = LoopManagers::new();
        managers
            .fallback()
            .record_failure(crate::fallback::FailureKind::Transient)
            .unwrap();
        managers.reset_all().unwrap();
        assert!(managers.fallback().active_model().unwrap().is_none());
    }

    #[test]
    fn test_reset_all_clears_observers() {
        use crate::observer::LoopObserver;
        use std::sync::Arc;

        struct NopObserver;
        impl LoopObserver for NopObserver {
            fn name(&self) -> &'static str {
                "NopObserver"
            }
        }

        let mut managers = LoopManagers::new();
        managers.register_observer(Arc::new(NopObserver));
        assert_eq!(managers.observers().len(), 1);
        managers.reset_all().unwrap();
        // Observer count persists across reset — reset_all calls
        // reset_all on each observer, it doesn't remove them.
        assert_eq!(managers.observers().len(), 1);
    }

    #[test]
    fn test_generic_bounds_accept_runtime() {
        fn accepts_observable(_: &impl Observable) {}
        fn accepts_detectable(_: &impl Detectable) {}
        fn accepts_fallback(_: &impl FallbackCapable) {}
        fn accepts_compactable(_: &impl Compactable) {}
        #[cfg(feature = "streaming")]
        fn accepts_stream_capable(_: &impl StreamCapable) {}
        fn accepts_pipeline(_: &impl PipelineAware) {}
        fn accepts_multi_bound(_: &(impl Observable + Detectable + FallbackCapable)) {}

        let managers = LoopManagers::new();
        accepts_observable(&managers);
        accepts_detectable(&managers);
        accepts_fallback(&managers);
        accepts_compactable(&managers);
        #[cfg(feature = "streaming")]
        accepts_stream_capable(&managers);
        accepts_pipeline(&managers);
        accepts_multi_bound(&managers);
    }
}

#[cfg(feature = "streaming")]
#[test]
fn the_fallback_stream_handler_carries_the_managers_guard() {
    // A handler-less bundle still serves its streaming turns
    // through a handler — the manager-owned fallback — and that
    // fallback reads the knobs the bundle carries, not the shared
    // armed default a bare passthrough would impose.
    let disarmed = LoopManagers::new().with_repetition_guard(
        crate::stream::repetition::RepetitionGuardConfig {
            enabled: false,
            ..crate::stream::repetition::RepetitionGuardConfig::default()
        },
    );
    assert!(
        !disarmed.stream_handler().repetition_config().enabled,
        "a disarmed manager governs its handler-less streaming path"
    );
    let retuned = LoopManagers::new().with_repetition_guard(
        crate::stream::repetition::RepetitionGuardConfig {
            min_repeats: 9,
            ..crate::stream::repetition::RepetitionGuardConfig::default()
        },
    );
    assert_eq!(
        retuned.stream_handler().repetition_config().min_repeats,
        9,
        "a retuned manager governs its handler-less streaming path"
    );
    assert!(
        crate::stream::handler::StreamHandler::passthrough_default()
            .repetition_config()
            .enabled,
        "the shared passthrough default stays armed and untouched"
    );
}

#[cfg(feature = "streaming")]
#[test]
fn set_stream_handler_adopts_the_handler_s_repetition_guard() {
    // Both installation APIs leave the same state behind: the
    // handler's own guard configuration becomes the bundle's.
    let mut managers = LoopManagers::new();
    managers.set_stream_handler(
        crate::stream::handler::StreamHandler::new().with_repetition_guard(
            crate::stream::repetition::RepetitionGuardConfig {
                enabled: false,
                ..crate::stream::repetition::RepetitionGuardConfig::default()
            },
        ),
    );
    assert!(
        !managers.repetition_guard().enabled,
        "the non-consuming install adopts the handler's knobs, as the builder does"
    );
    assert!(
        !crate::capabilities::StreamCapable::stream_handler(&managers)
            .repetition_config()
            .enabled,
        "the installed handler itself still carries its configuration"
    );
}
