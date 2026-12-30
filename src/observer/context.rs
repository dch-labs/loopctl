//! Typed context structs for [`LoopObserver`](crate::observer::LoopObserver) callbacks.
//!
//! Each struct carries the relevant fields for a specific lifecycle point.
//! Observers receive shared references (`&Context`) — the structs are
//! notification-only data carriers.

use std::sync::Arc;

use crate::message::Message;

/// Context for [`LoopObserver::on_run_start`](crate::observer::LoopObserver::on_run_start).
///
/// Carries the session identifier so observers can correlate lifecycle
/// events with a specific agent run. One run is one `run()` call on the
/// loop; a session may contain many runs.
#[derive(Debug, Clone)]
pub struct RunStartContext {
    /// Unique session identifier.
    ///
    /// Correlates all lifecycle events belonging to the same agent session.
    /// Stable across every `run()` call on the same loop.
    pub session_id: uuid::Uuid,
}

/// Context for [`LoopObserver::on_run_end`](crate::observer::LoopObserver::on_run_end).
///
/// Captures the run's completion status, optional error description, total
/// turns executed, and wall-clock duration in milliseconds.
/// `#[non_exhaustive]` so fields can be added in minor
/// releases — construct through [`new`](Self::new); struct
/// literals compile only inside the crate.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RunEndContext {
    /// Whether the run completed successfully.
    ///
    /// `true` when the run exited normally, `false` on error or cancellation.
    pub success: bool,

    /// Error description, if the run ended due to an error.
    ///
    /// `None` when [`success`](Self::success) is `true`.
    pub error: Option<String>,

    /// Total turns completed during this run.
    ///
    /// Counts only turns that finished; an in-flight turn at the time of
    /// a fatal error is not included.
    pub total_turns: usize,

    /// Run duration in milliseconds.
    ///
    /// Measured wall-clock from [`on_run_start`](crate::observer::LoopObserver::on_run_start)
    /// to [`on_run_end`](crate::observer::LoopObserver::on_run_end).
    pub duration_ms: u64,

    /// The figure source in force when the run ended.
    ///
    /// The engine fills this on every run-end event:
    /// [`Anchored`](FigureSource::Anchored) when a usage report was
    /// carrying the figure at run end — the provider's own input
    /// count plus an estimated tail — and
    /// [`Estimated`](FigureSource::Estimated) when the heuristic
    /// estimate was flying alone, the shape of a backend that never
    /// reported usable usage. The figure that drove the run's *last*
    /// window decision can differ in source: an anchor armed by the
    /// final response post-dates that decision, which flew on
    /// whatever figure preceded it. `None` appears only on
    /// host-constructed synthetic events; hosts surface the field so
    /// a usage-less backend's operator can see that no real number
    /// ever arrived.
    pub context_figure: Option<ContextFigureInfo>,

    /// The triggering input of a run that died on the context window.
    ///
    /// `Some(input)` only when the run ended in the overflow family —
    /// the provider refused an oversized prompt or the engine could
    /// not fit the conversation — carrying the user input that never
    /// completed, so a host can offer one-click resubmission after the
    /// user frees context (a manual compaction, a model switch). Every
    /// other ending leaves it `None`: their conversation survives
    /// salvage, and the input is recoverable from the history.
    pub unfinished_input: Option<String>,

    /// The run's usage-fed estimate-calibration ratio, in thousandths.
    ///
    /// `Some(ratio)` only when the provider reported usable
    /// `input_tokens` at least once during the loop's lifetime — the
    /// rolling correction between the engine's predicted payload and
    /// the backend's real tokenizer, applied to every context-size
    /// estimate since the first report (1000 = the estimates matched;
    /// 1500 = the backend reported half as many tokens again as
    /// predicted). `None` means no ground truth ever arrived: a
    /// backend that reports no usage leaves every estimate at the
    /// heuristic's own calibration, and the honest reading is "no
    /// data", not "ratio of one".
    pub calibration_ratio_bp: Option<u64>,

    /// Total input tokens the run's turns consumed.
    ///
    /// Saturating sum of the per-turn figures the provider reported —
    /// the run-level base for the usage-detail ratios below. Zero on a
    /// run whose backend never reported usage.
    pub input_tokens: u64,

    /// Total output tokens the run's turns produced.
    ///
    /// Saturating sum of the per-turn figures, matching
    /// [`input_tokens`](Self::input_tokens).
    pub output_tokens: u64,

    /// Total input tokens served from the provider's cache across the run.
    ///
    /// Saturating sum of the per-turn cached shares. `0` means no turn
    /// reported a cached share — unreported, not zero-known (the
    /// crate-wide usage-detail convention).
    pub cached_input_tokens: u64,

    /// Total tokens written to the provider's cache across the run.
    ///
    /// Saturating sum of the per-turn cache-write spends, with the same
    /// `0`-means-unreported convention as
    /// [`cached_input_tokens`](Self::cached_input_tokens).
    pub cache_write_tokens: u64,

    /// Total reasoning tokens inside the run's output.
    ///
    /// Saturating sum of the per-turn reasoning shares — a subset of
    /// [`output_tokens`](Self::output_tokens), never additional to it.
    /// `0` means no turn reported a reasoning share.
    pub reasoning_tokens: u64,

    /// The turn a paused run stopped after, when the run paused.
    ///
    /// `None` for a run that ended — completed, failed, or cancelled;
    /// `Some(turn)` for a run that returned cleanly to resume later, in
    /// which case [`success`](Self::success) is `true` and
    /// [`error`](Self::error) is `None`, since a pause is neither.
    pub paused_at: Option<usize>,
}

impl RunEndContext {
    /// Create a run-end context from its four facts.
    ///
    /// The construction path for code outside the crate — the type is
    /// `#[non_exhaustive]`, so struct literals compile only inside the
    /// crate. Hosts testing their observers build synthetic events
    /// through this constructor, which leaves the
    /// [`calibration_ratio_bp`](Self::calibration_ratio_bp) field at
    /// `None` — attach one with
    /// [`with_calibration_ratio`](Self::with_calibration_ratio) when a
    /// synthetic event needs one.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::observer::RunEndContext;
    ///
    /// let ctx = RunEndContext::new(true, None, 3, 1_500);
    /// assert!(ctx.success);
    /// assert_eq!(ctx.total_turns, 3);
    /// ```
    #[must_use]
    pub fn new(success: bool, error: Option<String>, total_turns: usize, duration_ms: u64) -> Self {
        Self {
            paused_at: None,
            success,
            error,
            total_turns,
            duration_ms,
            calibration_ratio_bp: None,
            context_figure: None,
            unfinished_input: None,
            input_tokens: 0,
            output_tokens: 0,
            cached_input_tokens: 0,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
        }
    }

    /// Attach run usage totals to a synthetic run-end context.
    ///
    /// The engine fills the five usage fields by summing the current
    /// run's turn records; this builder exists for observers exercising
    /// their run-end handling against staged totals (the same reason
    /// [`new`](Self::new) exists at all). Each detail figure follows the
    /// crate-wide convention: `0` means not reported.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::observer::RunEndContext;
    ///
    /// let ctx = RunEndContext::new(true, None, 2, 90)
    ///     .with_usage_totals(2_000, 300, 1_600, 100, 120);
    /// assert_eq!(ctx.input_tokens, 2_000);
    /// assert_eq!(ctx.cached_input_tokens, 1_600);
    /// assert_eq!(ctx.reasoning_tokens, 120);
    /// ```
    #[must_use]
    pub fn with_usage_totals(
        mut self,
        input_tokens: u64,
        output_tokens: u64,
        cached_input_tokens: u64,
        cache_write_tokens: u64,
        reasoning_tokens: u64,
    ) -> Self {
        self.input_tokens = input_tokens;
        self.output_tokens = output_tokens;
        self.cached_input_tokens = cached_input_tokens;
        self.cache_write_tokens = cache_write_tokens;
        self.reasoning_tokens = reasoning_tokens;
        self
    }

    /// Attach a calibration ratio to a synthetic run-end context.
    ///
    /// The engine fills the field from its own rolling state; this
    /// builder exists for observers exercising their run-end handling
    /// against a staged ratio (the same reason
    /// [`new`](Self::new) exists at all). Mirrors the field's units —
    /// integer thousandths, with 1000 the identity.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::observer::RunEndContext;
    ///
    /// let ctx = RunEndContext::new(true, None, 1, 40)
    ///     .with_calibration_ratio(Some(1_500));
    /// assert_eq!(ctx.calibration_ratio_bp, Some(1_500));
    /// ```
    #[must_use]
    pub fn with_calibration_ratio(mut self, ratio_bp: Option<u64>) -> Self {
        self.calibration_ratio_bp = ratio_bp;
        self
    }

    /// Attach the turn a paused run stopped after.
    ///
    /// `None` for a run that ended; the field says what a pause carries.
    /// The engine fills it from the run's own `paused_at`; this builder
    /// exists for observers exercising their run-end handling against a
    /// paused context.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::observer::RunEndContext;
    ///
    /// let ctx = RunEndContext::new(true, None, 1, 40).with_paused_at(Some(1));
    /// assert_eq!(ctx.paused_at, Some(1));
    /// ```
    #[must_use]
    pub fn with_paused_at(mut self, paused_at: Option<usize>) -> Self {
        self.paused_at = paused_at;
        self
    }

    /// Attach the driven-figure report to a synthetic run-end context.
    ///
    /// The engine fills the field from its own anchor state; this
    /// builder exists for observers exercising their run-end handling
    /// against a staged figure (the same reason
    /// [`new`](Self::new) exists at all).
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::observer::{ContextFigureInfo, FigureSource, RunEndContext};
    ///
    /// let ctx = RunEndContext::new(true, None, 2, 90).with_context_figure(Some(
    ///     ContextFigureInfo::new(FigureSource::Anchored).with_anchor_age_turns(Some(1)),
    /// ));
    /// assert_eq!(ctx.context_figure.as_ref().map(|f| f.source), Some(FigureSource::Anchored));
    /// ```
    #[must_use]
    pub fn with_context_figure(mut self, figure: Option<ContextFigureInfo>) -> Self {
        self.context_figure = figure;
        self
    }

    /// Attach the unfinished input to a synthetic run-end context.
    ///
    /// Mirrors the engine's overflow-family fill for hosts testing
    /// their resubmission affordances against synthetic events.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::observer::RunEndContext;
    ///
    /// let ctx = RunEndContext::new(false, Some("context exceeded".into()), 1, 12)
    ///     .with_unfinished_input(Some("rewrite the failing module".to_string()));
    /// assert_eq!(ctx.unfinished_input.as_deref(), Some("rewrite the failing module"));
    /// ```
    #[must_use]
    pub fn with_unfinished_input(mut self, input: Option<String>) -> Self {
        self.unfinished_input = input;
        self
    }
}

/// Which kind of figure drove a window decision.
///
/// Names the mechanism behind a compaction trigger or emergency-line
/// check, so a host can tell a real provider number from the
/// heuristic estimate flying alone. `#[non_exhaustive]` so later
/// sources (a disclosed window probe, a host-fed figure) widen
/// additively.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FigureSource {
    /// The last usage report carried the figure.
    ///
    /// The provider's own input count plus an estimated tail since
    /// the report; the error surface is the appends, not the history.
    Anchored,

    /// The calibrated heuristic estimate drove the figure.
    ///
    /// No usable usage report was in force — a usage-less backend, or
    /// the first request after an invalidating event (a compaction
    /// pass, a model change).
    Estimated,
}

/// The figure source in force when the run ended.
///
/// The payload of
/// [`RunEndContext::context_figure`](crate::observer::RunEndContext::context_figure):
/// the [`source`](Self::source) mechanism and, when anchored, how many
/// completed turns old the anchor was. Constructed by the engine;
/// hosts build synthetic instances through [`new`](Self::new) and the
/// additive builders.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ContextFigureInfo {
    /// The mechanism behind the figure.
    ///
    /// [`Anchored`](FigureSource::Anchored) when a usage report
    /// carried the last figure, [`Estimated`](FigureSource::Estimated)
    /// when the estimate flew alone.
    pub source: FigureSource,

    /// Completed turns since the anchoring report.
    ///
    /// `Some(age)` only when [`source`](Self::source) is
    /// [`Anchored`](FigureSource::Anchored) — how stale the real
    /// number is; every request re-anchors on a reporting backend, so
    /// ages beyond one mean reports stopped arriving.
    pub anchor_age_turns: Option<usize>,
}

impl ContextFigureInfo {
    /// A figure report from its source.
    ///
    /// The construction path for code outside the crate — the type is
    /// `#[non_exhaustive]`; chain [`with_anchor_age_turns`](Self::with_anchor_age_turns)
    /// for the anchored case.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::observer::{ContextFigureInfo, FigureSource};
    ///
    /// let info = ContextFigureInfo::new(FigureSource::Estimated);
    /// assert_eq!(info.source, FigureSource::Estimated);
    /// ```
    #[must_use]
    pub fn new(source: FigureSource) -> Self {
        Self {
            source,
            anchor_age_turns: None,
        }
    }

    /// Attach the anchor age to an anchored figure report.
    ///
    /// Meaningful only beside
    /// [`FigureSource::Anchored`]; the
    /// estimated arm carries `None`.
    #[must_use]
    pub fn with_anchor_age_turns(mut self, age: Option<usize>) -> Self {
        self.anchor_age_turns = age;
        self
    }
}

/// Context for [`LoopObserver::on_turn_start`](crate::observer::LoopObserver::on_turn_start).
///
/// Provides the turn number and the user query that initiated it.
#[derive(Debug, Clone)]
pub struct TurnStartContext {
    /// Turn number (0-indexed).
    ///
    /// Monotonically increasing within a session; resets on session restart.
    pub turn: usize,

    /// The user query that initiated this turn.
    ///
    /// Contains the full text of the latest user message added to the
    /// conversation before the turn began.
    pub query: String,
}

/// Context for [`LoopObserver::on_turn_end`](crate::observer::LoopObserver::on_turn_end).
///
/// Reports whether the turn succeeded, any error, its duration, the
/// token counts consumed during the turn, and the machine's history
/// snapshot as the turn ended.
/// `#[non_exhaustive]` so fields can be added in minor
/// releases; it is constructed by the engine — external code
/// reads it, never builds it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TurnEndContext {
    /// Whether this end completes a turn of the run a checkpoint carried.
    ///
    /// `true` only for the tool phase the first run resumed from a
    /// checkpoint settles: the pause landed before that turn's tools ran,
    /// and the resumed run reports its completion with the prior run's
    /// turn index — the new run's own turn of that index is still to come,
    /// so observers can tell the two apart.
    pub prior_run: bool,

    /// Whether a pause cut this turn short.
    ///
    /// `true` when the turn ended because a pause landed on a model call in
    /// flight: the call was stopped the way a cancellation stops it and
    /// nothing partial was committed, so `success` reads `false` and
    /// `error` names the cancellation while the turn is not a failure — the
    /// run parks right after it and reports the pause at its own end, as
    /// [`RunEndContext::paused_at`](RunEndContext::paused_at).
    pub paused: bool,

    /// Turn number.
    ///
    /// Matches the value passed to the corresponding
    /// [`on_turn_start`](crate::observer::LoopObserver::on_turn_start).
    pub turn: usize,

    /// Whether the turn completed successfully.
    ///
    /// `false` if the turn was interrupted by an error or cancellation.
    pub success: bool,

    /// Error description, if the turn failed.
    ///
    /// `None` when [`success`](Self::success) is `true`.
    pub error: Option<String>,

    /// Wall-clock duration of the turn in milliseconds.
    ///
    /// Measured from [`on_turn_start`](crate::observer::LoopObserver::on_turn_start)
    /// to [`on_turn_end`](crate::observer::LoopObserver::on_turn_end).
    pub duration_ms: u64,

    /// Input tokens consumed this turn.
    ///
    /// Sum of tokens in the prompt sent to the model.
    pub input_tokens: u64,

    /// Output tokens generated this turn.
    ///
    /// Sum of tokens across all assistant responses in the turn,
    /// including intermediate tool-call rounds.
    pub output_tokens: u64,

    /// Why the model stopped producing output for this turn.
    ///
    /// Mirrors [`Turn::stop_reason`](crate::engine::core::Turn::stop_reason)
    /// from the run record, so an observer sees the truncation-vs-finished
    /// distinction without reading the record back.
    /// [`MaxTokens`](crate::stream::StreamStopReason::MaxTokens) marks a
    /// truncated answer even though [`success`](Self::success) is `true`. A
    /// turn that failed before the model finished carries the
    /// [`EndTurn`](crate::stream::StreamStopReason::EndTurn) default — the
    /// [`error`](Self::error) field tells that story.
    pub stop_reason: crate::stream::StreamStopReason,

    /// The engine's context-size estimate at the moment the turn ended.
    ///
    /// The same figure
    /// [`LoopMachine::context_tokens`](crate::engine::core::LoopMachine::context_tokens)
    /// reports at rest: the estimated payload the provider would
    /// receive — history plus per-request overhead and known
    /// transients — multiplied by the engine's usage-fed calibration
    /// ratio once usable usage reports have arrived (identity until
    /// then; the ratio itself is observable per run through
    /// [`RunEndContext::calibration_ratio_bp`](crate::observer::RunEndContext::calibration_ratio_bp)).
    /// Distinct from
    /// [`input_tokens`](Self::input_tokens), which is the provider's
    /// after-the-fact count of the call it actually served: this is
    /// the engine's forward-looking estimate, present even when the
    /// provider reports no usage.
    pub context_tokens: u64,

    /// The compaction denominator the run actually measured against.
    ///
    /// The resolved context window — the client's disclosed window
    /// when the provider offers one (see
    /// [`ApiClient::model_context_window`](crate::api::ApiClient::model_context_window)),
    /// otherwise the session's declared
    /// [`context_window`](crate::config::SessionConfig::context_window)
    /// — frozen for the run's whole life so the trigger and the
    /// emergency line share one number. `None` when the window policy
    /// is disabled (a resolved window of zero): there is no
    /// denominator to report. Divide
    /// [`context_tokens`](Self::context_tokens) by this field for a
    /// utilization view against the limit the engine enforced.
    pub context_window: Option<u64>,

    /// The machine's history as this turn ended.
    ///
    /// On a successful turn end: the committed history followed by the
    /// run's turns so far, ending with this turn's complete exchange —
    /// exactly
    /// [`full_history`](crate::engine::core::LoopMachine::full_history)
    /// at the event, a coherent set a host may snapshot or seed a
    /// resume from. On a failed turn end: the committed
    /// [`history`](crate::engine::core::LoopMachine::history) only —
    /// an interrupted exchange never rides. Shared behind an [`Arc`]
    /// so multiple observers receive the same snapshot without a copy
    /// each; this is the read a persisting host would otherwise be
    /// unable to make while
    /// [`run`](crate::engine::core::Loop::run) holds the loop.
    pub history: Arc<Vec<Message>>,

    /// Input tokens this turn served from the provider's cache.
    ///
    /// The turn's cached share verbatim from the provider's usage
    /// report (see [`Usage::cached_input_tokens`](crate::stream::Usage::cached_input_tokens)).
    /// `0` means the provider reported no cached share — unreported,
    /// not zero-known.
    pub cached_input_tokens: u64,

    /// Tokens this turn wrote to the provider's cache.
    ///
    /// The turn's cache-creation spend verbatim from the provider's
    /// usage report (see
    /// [`Usage::cache_write_tokens`](crate::stream::Usage::cache_write_tokens)),
    /// with the same `0`-means-unreported convention.
    pub cache_write_tokens: u64,

    /// Reasoning tokens inside this turn's output.
    ///
    /// The turn's reasoning share verbatim from the provider's usage
    /// report (see
    /// [`Usage::reasoning_tokens`](crate::stream::Usage::reasoning_tokens)) —
    /// a subset of [`output_tokens`](Self::output_tokens), never
    /// additional to it. `0` means unreported.
    pub reasoning_tokens: u64,
}

/// Context for [`LoopObserver::on_stream_success`](crate::observer::LoopObserver::on_stream_success).
///
/// Provides the model name, the input/output token counts for a
/// successful streaming response, and the cache/reasoning detail the
/// provider reported with them.
///
/// `input_tokens` is the **cache-aware prompt total**: adapters on
/// wire families that report their raw input excluding cache traffic
/// (the Anthropic family) normalize it before it reaches this context,
/// so the figure is the size of the prompt actually served — it never
/// shrinks turn over turn as an uncached remainder would. The detail
/// fields are the per-request shares; `0` means not reported.
///
/// `#[non_exhaustive]` so fields can be added in minor releases —
/// construct through [`new`](Self::new); struct literals compile only
/// inside the crate.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StreamContext {
    /// Turn number.
    ///
    /// Identifies which turn this stream response belongs to.
    pub turn: usize,

    /// Model that was streamed.
    ///
    /// The model identifier used for this request, which may differ from
    /// the session default when model fallback occurred.
    pub model: String,

    /// Input tokens consumed.
    ///
    /// Tokens in the prompt sent to the model for this request — the
    /// cache-aware total, including any share the provider served from
    /// its prompt cache.
    pub input_tokens: u64,

    /// Output tokens generated.
    ///
    /// Tokens in the model's streamed response, including any
    /// reasoning share reported inside it.
    pub output_tokens: u64,

    /// Input tokens this request served from the provider's cache.
    ///
    /// The per-request cached share (see
    /// [`Usage::cached_input_tokens`](crate::stream::Usage::cached_input_tokens));
    /// `0` means the provider reported no cached share — unreported,
    /// not zero-known, so a hit-rate display treats it as no data.
    pub cached_input_tokens: u64,

    /// Tokens this request wrote to the provider's cache.
    ///
    /// The per-request cache-creation spend (see
    /// [`Usage::cache_write_tokens`](crate::stream::Usage::cache_write_tokens));
    /// `0` means unreported.
    pub cache_write_tokens: u64,

    /// Reasoning tokens inside this request's output.
    ///
    /// The per-request reasoning share (see
    /// [`Usage::reasoning_tokens`](crate::stream::Usage::reasoning_tokens)) —
    /// a subset of [`output_tokens`](Self::output_tokens), never
    /// additional to it. `0` means unreported.
    pub reasoning_tokens: u64,
}

impl StreamContext {
    /// Create a stream-success context from its per-request facts.
    ///
    /// The construction path for code outside the crate — the type is
    /// `#[non_exhaustive]`, so struct literals compile only inside the
    /// crate. Hosts testing their observers build synthetic events
    /// through this constructor, which leaves the usage detail at zero;
    /// attach it with
    /// [`with_usage_detail`](Self::with_usage_detail) when a synthetic
    /// event needs it.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::observer::StreamContext;
    ///
    /// let ctx = StreamContext::new(0, "claude-3", 1_200, 40);
    /// assert_eq!(ctx.input_tokens, 1_200);
    /// assert_eq!(ctx.cached_input_tokens, 0);
    /// ```
    #[must_use]
    pub fn new(
        turn: usize,
        model: impl Into<String>,
        input_tokens: u64,
        output_tokens: u64,
    ) -> Self {
        Self {
            turn,
            model: model.into(),
            input_tokens,
            output_tokens,
            cached_input_tokens: 0,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
        }
    }

    /// Attach usage detail to a synthetic stream-success context.
    ///
    /// The engine fills the three detail fields from the provider's
    /// usage report; this builder exists for observers exercising their
    /// stream-success handling against staged shares (the same reason
    /// [`new`](Self::new) exists at all). Each figure follows the
    /// crate-wide convention: `0` means not reported.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::observer::StreamContext;
    ///
    /// let ctx = StreamContext::new(1, "gpt-4o", 1_000, 90)
    ///     .with_usage_detail(900, 0, 64);
    /// assert_eq!(ctx.cached_input_tokens, 900);
    /// assert_eq!(ctx.reasoning_tokens, 64);
    /// ```
    #[must_use]
    pub fn with_usage_detail(
        mut self,
        cached_input_tokens: u64,
        cache_write_tokens: u64,
        reasoning_tokens: u64,
    ) -> Self {
        self.cached_input_tokens = cached_input_tokens;
        self.cache_write_tokens = cache_write_tokens;
        self.reasoning_tokens = reasoning_tokens;
        self
    }
}

/// Context for [`LoopObserver::on_stream_failure`](crate::observer::LoopObserver::on_stream_failure).
///
/// Carries the model name and the [`LoopError`](crate::error::LoopError)
/// that caused the streaming failure.
#[derive(Debug, Clone)]
pub struct StreamFailureContext {
    /// Turn number.
    ///
    /// Identifies which turn this failure occurred in.
    pub turn: usize,

    /// Model that failed.
    ///
    /// The model identifier used for the failed request.
    pub model: String,

    /// The error that occurred.
    ///
    /// See [`LoopError`](crate::error::LoopError) for the full set of
    /// failure categories.
    pub error: crate::error::LoopError,
}

/// Context for [`LoopObserver::on_response`](crate::observer::LoopObserver::on_response).
///
/// Contains the model's text response and optional token usage
/// for the turn.
#[derive(Debug, Clone)]
pub struct ResponseContext {
    /// Turn number.
    ///
    /// Identifies which turn produced this response.
    pub turn: usize,

    /// The model's text response.
    ///
    /// Concatenated text content from the assistant message.
    /// Tool-call content is excluded; see [`ToolPostContext`]
    /// for tool result information.
    pub text: String,

    /// Token usage for this turn, if available.
    ///
    /// Populated when the API returns usage data in the
    /// streaming response. `None` when the provider does
    /// not report usage.
    pub usage: Option<crate::stream::Usage>,
}

/// Context for [`LoopObserver::on_text_delta`](crate::observer::LoopObserver::on_text_delta).
///
/// Carries one incremental text chunk from the model's streaming response. Fires
/// once per `IndexedDelta(Text)` event, *during* the stream — as opposed to
/// [`ResponseContext`], which fires once after the whole assistant text is
/// assembled.
///
/// Concatenate `delta` across all `on_text_delta` calls for a given `turn`, in
/// arrival order, to reconstruct the per-turn text. Observers that need a
/// running total maintain their own accumulator; the context carries only the
/// per-chunk slice.
///
/// # Examples
///
/// ```
/// use loopctl::observer::TextDeltaContext;
///
/// let ctx = TextDeltaContext { turn: 0, delta: "Hello".to_string() };
/// assert_eq!(ctx.turn, 0);
/// assert_eq!(ctx.delta, "Hello");
/// ```
#[derive(Debug, Clone)]
pub struct TextDeltaContext {
    /// Turn number (0-indexed).
    ///
    /// Matches the `turn` passed to the surrounding
    /// [`on_turn_start`](crate::observer::LoopObserver::on_turn_start) /
    /// [`on_turn_end`](crate::observer::LoopObserver::on_turn_end) and to
    /// [`ResponseContext::turn`]. Lets observers correlate deltas with the
    /// turn they belong to and detect a fresh turn.
    pub turn: usize,

    /// The incremental text chunk for this delta.
    ///
    /// A small fragment of the assistant's text output. Concatenate in arrival
    /// order per turn to reconstruct the full text. No normalization, no
    /// trimming — what the provider sent, verbatim.
    pub delta: String,
}

/// Context for [`LoopObserver::on_thinking_delta`](crate::observer::LoopObserver::on_thinking_delta).
///
/// Carries one incremental reasoning ("thinking") chunk. Parallel in shape to
/// [`TextDeltaContext`]: same fields, same lifetime semantics (concatenate in
/// arrival order per turn to reconstruct the full reasoning trace). Reasoning
/// is distinct from the assistant's visible text and is never included in
/// [`ResponseContext`].
///
/// # Empty deltas
///
/// An empty `delta` arrives when the event carries something other
/// than displayable reasoning — a redacted block's opaque payload
/// (e.g. Anthropic `redacted_thinking`) or a block signature.
/// Consumers should render a placeholder, not the empty string.
///
/// # Example
///
/// ```
/// use loopctl::observer::ThinkingDeltaContext;
///
/// let ctx = ThinkingDeltaContext { turn: 0, delta: "considering options…".to_string() };
/// assert_eq!(ctx.turn, 0);
/// assert_eq!(ctx.delta, "considering options…");
/// ```
#[derive(Debug, Clone)]
pub struct ThinkingDeltaContext {
    /// Turn number (0-indexed), matching `on_turn_start` / `on_turn_end`.
    ///
    /// Same value [`TextDeltaContext::turn`] carries for the same turn, so an
    /// observer can interleave thinking and text deltas correctly.
    pub turn: usize,

    /// The incremental reasoning chunk. Concatenate in arrival order per turn.
    ///
    /// Empty when the delta carries something other than displayable
    /// reasoning — a redacted block's opaque payload or a block
    /// signature; render a placeholder, not the empty string.
    pub delta: String,
}

/// Why the stream handler is starting a new attempt.
///
/// Carried on [`AttemptResetContext::cause`] so an observer can tell what
/// ended the attempt a reset discards: the transport ladder re-sending
/// after a failure that is not the request's own deadline, a stream that
/// ended without its terminal event, the rate-limit ladder re-sending after
/// a 429/503/529 answer, or the request's own deadline elapsing — which
/// cuts a healthy stream at the same mark on every retry.
///
/// # Examples
///
/// ```
/// use loopctl::observer::AttemptResetCause;
///
/// let cause = AttemptResetCause::RequestDeadline;
/// assert_ne!(cause, AttemptResetCause::Transport);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AttemptResetCause {
    /// The transport ladder is re-sending after a failure that is not the
    /// request's own deadline.
    ///
    /// A carrier error — the "connection lost" a host reads it as — a
    /// stream event that would not accumulate, or the handler's own
    /// per-event timeout elapsing.
    Transport,

    /// The stream ended without the provider's terminal event.
    ///
    /// The `MessageStop` never arrived, so what did arrive may be a
    /// cut-off answer; the retry replays the whole stream.
    Truncated,

    /// The rate-limit ladder is re-sending after a 429, 503 or 529 answer.
    ///
    /// The re-send honours the server's `Retry-After` where one came and
    /// draws on [`RateLimitConfig`](crate::stream::RateLimitConfig)'s budget
    /// rather than the transport ladder's.
    RateLimited,

    /// The request's own deadline elapsed.
    ///
    /// The carrier reported the failure as
    /// [`ApiError::is_timeout`](crate::api::error::ApiError::is_timeout):
    /// the attempt died at a deadline the next attempt would carry too, and
    /// a turn whose every attempt died this way skips the non-streaming
    /// fallback rather than spending one more deadline on it.
    RequestDeadline,
}

/// Context for [`LoopObserver::on_attempt_reset`](crate::observer::LoopObserver::on_attempt_reset).
///
/// Fired once before the first event of each retried stream attempt — never
/// before the first attempt — telling delta-buffering observers to discard
/// the failed attempt's partial text/thinking for the same turn, and
/// carrying the [`cause`](Self::cause) the handler is re-sending for. The cue
/// covers retries only: it never fires after a final stream failure or for
/// a non-streaming fallback, which surface through `on_stream_failure` /
/// `on_response` instead.
///
/// # Examples
///
/// ```
/// use loopctl::observer::{AttemptResetCause, AttemptResetContext};
///
/// let ctx = AttemptResetContext {
///     turn: 0,
///     attempt: 2,
///     cause: AttemptResetCause::Transport,
/// };
/// assert_eq!(ctx.turn, 0);
/// assert_eq!(ctx.attempt, 2);
/// assert_eq!(ctx.cause, AttemptResetCause::Transport);
/// ```
#[derive(Debug, Clone)]
pub struct AttemptResetContext {
    /// Turn number (0-indexed), matching `on_turn_start` / `on_turn_end`.
    ///
    /// Same value [`ThinkingDeltaContext::turn`] carries for the same
    /// turn, so an observer can key its per-turn delta buffer by it.
    pub turn: usize,

    /// The attempt the stream is entering, 1-indexed.
    ///
    /// The first attempt never fires a reset; the first retry carries
    /// `2`. A turn's resets are consecutive from the handler's retry
    /// ladder.
    pub attempt: usize,

    /// What ended the attempt this reset discards.
    ///
    /// The handler's own reason for re-sending — see
    /// [`AttemptResetCause`] — so an observer can word the reset it shows
    /// from what happened rather than assuming a lost connection.
    pub cause: AttemptResetCause,
}

/// Context for [`LoopObserver::on_gate_decision`](crate::observer::LoopObserver::on_gate_decision).
///
/// One permission-gate verdict, as the engine emitted it. Fired when
/// the deciding record becomes final — a middleware's after the
/// dispatch returns, a parked ask's denial at the park, an approved
/// ask's at the dispatch return or at the exit that stopped its call —
/// so every gated dispatch produces exactly one, while dispatches no
/// gate consulted produce none. Engine-level gates also emit records
/// with no dispatch at all: a budget refusal refuses the next turn's
/// model request before any tool is called, so its record stands
/// alone — no surrounding tool events, an empty `call_id`. The
/// `call_id` pairs a dispatch decision with the surrounding
/// [`on_tool_pre`](crate::observer::LoopObserver::on_tool_pre) /
/// [`on_tool_post`](crate::observer::LoopObserver::on_tool_post)
/// events; the decision itself carries the tool, the argument digest,
/// the verdict, and the rule provenance.
#[derive(Debug, Clone)]
pub struct GateDecisionContext {
    /// Turn number, 0-indexed.
    ///
    /// The turn whose dispatch the gate decided about, matching the
    /// value on the surrounding tool events; for engine-level
    /// decisions, the turn whose request was refused.
    pub turn: usize,

    /// The model-assigned call id the decision is about.
    ///
    /// Pairs this record with the dispatch's `tool.call` /
    /// `tool.result` ledger lines and its pre/post observer events;
    /// empty for engine-level decisions that are not about a tool
    /// call, such as a budget refusal.
    pub call_id: String,

    /// The decision itself.
    ///
    /// Verdict, argument digest, rule id and source, matched
    /// pattern, reason, and the engine-stamped timestamp.
    pub decision: crate::tool::permission::GateDecision,
}

/// Context for [`LoopObserver::on_budget_warn`](crate::observer::LoopObserver::on_budget_warn).
///
/// The budget gate's soft-line crossing report: which budget line
/// crossed, the spend at the crossing, and the hard limit the soft
/// line derives from — the numbers a "N of M" warning needs.
///
/// # Examples
///
/// ```
/// use loopctl::observer::BudgetWarnContext;
///
/// let ctx = BudgetWarnContext {
///     dimension: loopctl::budget::BudgetDimension::Tokens,
///     spent: 8_100,
///     limit: 10_000,
/// };
/// assert_eq!(ctx.spent, 8_100);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetWarnContext {
    /// The budget line whose soft threshold was crossed.
    ///
    /// Tokens, turns, or wall-clock — the same vocabulary the
    /// exhausted error and the gate records use.
    pub dimension: crate::budget::BudgetDimension,

    /// The spend at the crossing.
    ///
    /// Tokens or turns counted, or elapsed milliseconds for the
    /// wall-clock line.
    pub spent: u64,

    /// The hard limit the soft line derives from.
    ///
    /// The operator's configured ceiling, not the derived soft
    /// line, so consumers report spend against the number that was
    /// set.
    pub limit: u64,
}

/// Context for [`LoopObserver::on_tool_call_received`](crate::observer::LoopObserver::on_tool_call_received).
///
/// Fired once per tool call after the streaming response has been accumulated
/// and before dispatch of that call begins — strictly earlier than
/// [`ToolPreContext`]. Use this to surface a pending indicator the moment the
/// model decides to call a tool, before execution starts.
///
/// Unlike [`ToolPreContext`], this context also carries the call's `input`,
/// because the input is fully known at accumulation time and downstream
/// consumers may want to render it before execution. It fires exactly once per
/// call regardless of how many recovery retries the call later undergoes.
///
/// # Examples
///
/// ```
/// use loopctl::observer::ToolCallReceivedContext;
///
/// let ctx = ToolCallReceivedContext {
///     turn: 0,
///     tool: "edit".to_string(),
///     call_id: "call_1".to_string(),
///     input: serde_json::json!({"path": "/tmp/a"}),
/// };
/// assert_eq!(ctx.tool, "edit");
/// assert_eq!(ctx.call_id, "call_1");
/// ```
#[derive(Debug, Clone)]
pub struct ToolCallReceivedContext {
    /// Turn number (0-indexed).
    ///
    /// Matches the value passed to the corresponding `on_response` and
    /// `on_tool_pre` for the same assistant message.
    pub turn: usize,

    /// Tool name.
    ///
    /// Matches the name the tool was registered under. Same value as
    /// [`ToolPreContext::tool`] for the same call.
    pub tool: String,

    /// Tool call ID assigned by the API.
    ///
    /// Correlates with [`ToolPreContext::tool_call_id`] for the same call.
    pub call_id: String,

    /// JSON input the model supplied for this call.
    ///
    /// The full input object, as accumulated from the stream. Not present on
    /// `ToolPreContext` (which fires later but omits input).
    pub input: serde_json::Value,
}

/// Context for [`LoopObserver::on_tool_pre`](crate::observer::LoopObserver::on_tool_pre).
///
/// Sent before a tool is executed, providing the tool name and
/// the call ID assigned by the API.
/// `#[non_exhaustive]` so fields can be added in minor
/// releases; it is constructed by the engine — external code
/// reads it, never builds it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ToolPreContext {
    /// Whether this call belongs to the turn a checkpoint carried.
    ///
    /// `true` only for the dispatch the first run resumed from a checkpoint
    /// settles: the call is the prior run's, reported under the prior run's
    /// turn index while the new run's own turn of that index is still to
    /// come, so observers can keep it out of the new run's record.
    pub prior_run: bool,

    /// Turn number.
    ///
    /// Identifies which turn this tool call belongs to.
    pub turn: usize,

    /// Tool name.
    ///
    /// Matches the name the tool was registered under.
    pub tool: String,

    /// Tool call ID from the API response.
    ///
    /// Unique identifier assigned by the model for this specific
    /// tool invocation, used to correlate with the tool result.
    pub tool_call_id: String,
}

/// Context for [`LoopObserver::on_tool_post`](crate::observer::LoopObserver::on_tool_post).
///
/// Sent after a tool completes, providing the tool name, a hash
/// of the output, whether an error occurred, and the execution duration.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ToolPostContext {
    /// Whether this call belongs to the turn a checkpoint carried.
    ///
    /// `true` exactly when its [`ToolPreContext::prior_run`] was: the
    /// restored dispatch's result is the prior run's, under the prior run's
    /// turn index.
    pub prior_run: bool,

    /// The model-issued call id this result answers.
    ///
    /// Mirrors [`ToolPreContext::tool_call_id`](crate::observer::ToolPreContext::tool_call_id)
    /// so observers can pair pre/post events exactly — including
    /// same-tool retries and parallel calls, where the `(turn, tool)`
    /// pair is ambiguous.
    pub tool_call_id: String,

    /// Turn number.
    ///
    /// Identifies which turn this tool result belongs to.
    pub turn: usize,

    /// Tool name.
    ///
    /// Matches the name the tool was registered under.
    pub tool: String,

    /// Deterministic hash of the tool output, if available.
    ///
    /// Used by loop detection to identify repeated tool results
    /// without exposing the full output content.
    pub result_hash: Option<u64>,

    /// Whether the tool returned an error.
    ///
    /// `true` when the tool execution resulted in an error
    /// response rather than a successful output.
    pub is_error: bool,

    /// Wall-clock execution duration.
    ///
    /// Measured from tool dispatch to completion, including any
    /// permission prompts.
    pub duration: std::time::Duration,

    /// Advisory rendering hint forwarded from the tool's
    /// [`ToolOutput`](crate::tool::ToolOutput).
    ///
    /// `None` when the call was blocked before execution (no `ToolOutput`
    /// exists), when the tool set no hint, or on error/panic paths.
    /// Presentation layers read this to pick a render strategy; loop code
    /// never reads it.
    pub display_hint: Option<crate::tool::DisplayHint>,
}

/// Context for [`LoopObserver::on_compaction`](crate::observer::LoopObserver::on_compaction).
///
/// Reports the estimated token counts before and after compaction and the
/// number of tokens saved.
/// `#[non_exhaustive]` so fields can be added in minor
/// releases; it is constructed by the engine — external code
/// reads it, never builds it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CompactedContext {
    /// Estimated token count before compaction.
    ///
    /// The payload estimate before the compactor ran — the history plus
    /// the per-request overhead (system prompt, tool schemas) —
    /// reconstructed from `tokens_after + tokens_saved`.
    pub tokens_before: u64,

    /// Estimated token count after compaction.
    ///
    /// The payload estimate of the compacted history plus the same
    /// overhead. Transient context (contributors, retrieved memories)
    /// is not part of it — a retried turn regenerates its own, so
    /// this number does not predict the next request's size when
    /// transients ride it.
    pub tokens_after: u64,

    /// Estimated tokens saved by compaction.
    ///
    /// `tokens_before - tokens_after`, the net reduction achieved by
    /// the compactor.
    pub tokens_saved: u64,

    /// Why this pass ran.
    ///
    /// The [`CompactReason`](crate::compact::CompactReason) that
    /// triggered the pass — threshold, emergency, or manual — the same
    /// value the pre-compaction event carried, so a start/end pair can
    /// be matched without guessing.
    pub reason: crate::compact::CompactReason,

    /// How many messages this pass removed from the feed.
    ///
    /// The size of the evicted slice the engine handed to the demotion
    /// sink before adopting the compacted history — message-granular,
    /// in conversation order, empty on genuinely-unchanged passes.
    /// Pairs with the sink's own delivery record to reconcile what
    /// left the window against what memory received.
    pub evicted_messages: usize,

    /// The full pass statistics.
    ///
    /// Everything [`CompactTelemetry`](crate::compact::CompactTelemetry)
    /// computes for this pass — pre/post message-shape breakdowns,
    /// role-scoped token distribution, density, compression ratio,
    /// headroom against the manager's window, duration, and the
    /// compactor name when the host supplied one. The three flat
    /// token fields above stay payload-comparable; this field is the
    /// history-only deep view.
    pub telemetry: crate::compact::CompactTelemetry,

    /// The compactor's stage trail for this pass.
    ///
    /// A copy of [`CompactionOutcome`'s stage
    /// field](crate::compact::CompactionOutcome::stage): one line
    /// naming each internal stage the pass declined through — with its
    /// reason — and the stage that won, e.g. `QaSummarizer: error
    /// sending request; StructuredSummarizer (won)`. `None` when the
    /// configured compactor reports no internal stages, so a host
    /// distinguishes "no provenance available" from "a chain stage
    /// carried the pass" without installing a tracing subscriber.
    pub stage: Option<String>,
}

/// Context for
/// [`LoopObserver::on_compaction_failed`](crate::observer::LoopObserver::on_compaction_failed).
///
/// The pass-failure notification: fired when a compaction pass was
/// attempted and died, so a display layer can row it like a retry
/// episode even with no tracing subscriber installed. The matching
/// [`on_pre_compaction`](crate::observer::LoopObserver::on_pre_compaction)
/// already fired at pass start; the success
/// [`on_compaction`](crate::observer::LoopObserver::on_compaction)
/// never follows. `#[non_exhaustive]` so fields can be added in minor
/// releases; it is constructed by the engine — external code reads it,
/// never builds it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CompactionFailedContext {
    /// Why the pass ran.
    ///
    /// The [`CompactReason`](crate::compact::CompactReason) that
    /// triggered the failed pass — the same value the pass-start
    /// event carried, so the pair matches without guessing.
    pub reason: crate::compact::CompactReason,

    /// The turn the pass ran in.
    ///
    /// The engine's current turn number, matching the turn carried by
    /// the surrounding turn-start/turn-end events.
    pub turn: usize,

    /// Estimated token count before the failed pass.
    ///
    /// The payload estimate the pass ran against — the history plus
    /// the per-request overhead, the same figure the pass-start event
    /// reported.
    pub tokens_before: u64,

    /// The context window the pass was compacting toward.
    ///
    /// The configured [`ContextManager`](crate::compact::ContextManager)
    /// window, so an observer can compute utilization at failure
    /// without holding the configuration itself.
    pub context_window: u64,

    /// The compactor's own error text, the doesn't-fit marker, or the
    /// deferral notice.
    ///
    /// `Some(cause)` when a compactor ran and errored — the verbatim
    /// text the run failure's `cause` field also carries. `None` when
    /// the pass *succeeded* but its result still did not fit the
    /// window: a different failure (the compactor did its job and the
    /// conversation still overflows), reported through the same event
    /// so hosts have one place to watch. `Some(notice)` on the
    /// non-fatal deferral — a threshold-triggered pass that shrank
    /// nothing on a payload still under the window, after which the
    /// run continues serving; the notice names the deferral, so an
    /// observer can tell it from a cause-carrying death.
    pub error: Option<String>,
}

/// Context for
/// [`LoopObserver::on_pre_compaction`](crate::observer::LoopObserver::on_pre_compaction).
///
/// The pass-start notification: fired when a compaction pass is about
/// to run, before the pre-compact hooks are consulted, so observers
/// can pair start and end. The outcome is not yet known — a pass that
/// the hooks veto, the run's cancellation cuts short, or the manager
/// classifies as no action still fires this event and simply never
/// fires the matching
/// [`on_compaction`](crate::observer::LoopObserver::on_compaction).
/// `#[non_exhaustive]` so fields can be added in minor
/// releases; it is constructed by the engine — external code
/// reads it, never builds it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PreCompactionContext {
    /// Why the pass is starting.
    ///
    /// The [`CompactReason`](crate::compact::CompactReason) that
    /// triggered the pass — threshold, emergency, or manual.
    pub reason: crate::compact::CompactReason,

    /// The turn the pass runs in.
    ///
    /// The engine's current turn number, matching the turn carried by
    /// the surrounding turn-start/turn-end events.
    pub turn: usize,

    /// Estimated token count before compaction.
    ///
    /// The payload estimate the compaction decision was made against —
    /// the history plus per-request overhead, the same figure the
    /// post-event's `tokens_before` will report.
    pub tokens_before: u64,

    /// The context window the pass compacts toward.
    ///
    /// The configured [`ContextManager`](crate::compact::ContextManager)
    /// window, so an observer can compute utilization at pass start
    /// without holding the configuration itself.
    pub context_window: u64,

    /// How many messages the pass operates on.
    ///
    /// The history length at pass start — the input size, before any
    /// reduction.
    pub message_count: usize,

    /// Unique session identifier.
    ///
    /// Correlates the event with the session's other lifecycle events;
    /// stable across every `run()` call on the same loop.
    pub session_id: uuid::Uuid,
}

/// Context for [`LoopObserver::on_fallback`](crate::observer::LoopObserver::on_fallback).
///
/// Indicates which model failed (`from`) and which replacement
/// model was selected (`to`).
#[derive(Debug, Clone)]
pub struct FallbackContext {
    /// Model that failed.
    ///
    /// The model identifier that produced the error triggering fallback.
    pub from: String,

    /// Replacement model.
    ///
    /// The model identifier that will be used for subsequent requests.
    pub to: String,
}

/// Context for
/// [`LoopObserver::on_transport_fallback`](crate::observer::LoopObserver::on_transport_fallback).
///
/// Fired when a turn is served by the non-streaming transport fallback —
/// streaming exhausted its retry ceiling and the handler's last-chance
/// `create_message` produced the answer. The fallback itself is a
/// degradation report, not a failure, and the turn proceeds normally from
/// here; unrelated policies can still abort the turn afterwards, in which
/// case no flagged record exists for it (see
/// [`on_transport_fallback`](crate::observer::LoopObserver::on_transport_fallback)
/// for the tally-vs-count distinction).
/// `#[non_exhaustive]` so fields can be added in minor
/// releases; it is constructed by the engine — external code
/// reads it, never builds it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TransportFallbackContext {
    /// Turn number.
    ///
    /// Matches the value passed to the corresponding
    /// [`on_turn_start`](crate::observer::LoopObserver::on_turn_start) —
    /// the event fires after the turn's model response is known and before
    /// its [`on_turn_end`](crate::observer::LoopObserver::on_turn_end).
    pub turn: usize,

    /// Why the fallback response's model stopped.
    ///
    /// The stop reason carried by the non-streaming response, the same
    /// value the turn's record holds in
    /// [`Turn::stop_reason`](crate::engine::core::Turn::stop_reason).
    pub stop_reason: crate::stream::StreamStopReason,
}

/// Context for
/// [`LoopObserver::on_repetition_detected`](crate::observer::LoopObserver::on_repetition_detected).
///
/// Emitted when the repetition guard aborts a degenerate generation
/// loop — one byte window of the assistant text repeated verbatim
/// enough consecutive times, or one character run past the guard's
/// runaway line. The turn fails with the paired
/// [`RepetitionDetected`](crate::error::LoopError::RepetitionDetected)
/// error; this event is the observability half, carrying the verdict's
/// numbers so hosts can log, alert, or teach without pattern-matching
/// the error text. The partial text stays available to the host
/// through the per-delta observers (`on_text_delta`,
/// `on_thinking_delta`) up to the aborting delta.
#[derive(Debug, Clone)]
pub struct RepetitionDetectedContext {
    /// Turn number.
    ///
    /// The turn whose model call degenerated; pairs with the turn's
    /// [`on_turn_start`](crate::observer::LoopObserver::on_turn_start)
    /// and the failed-turn [`on_turn_end`](crate::observer::LoopObserver::on_turn_end).
    pub turn: usize,

    /// The repeating window's length, in bytes.
    ///
    /// The smallest qualifying period at detection time — the figure
    /// [`RepetitionGuardConfig::min_period_bytes`](crate::stream::repetition::RepetitionGuardConfig::min_period_bytes)
    /// bounds; for a single-character runaway, the character's UTF-8
    /// length instead.
    pub period_bytes: u64,

    /// The consecutive verbatim copies that triggered the abort.
    ///
    /// The verdict threshold, not a census of how far the loop ran; for
    /// a single-character runaway, the copies it took to reach the line.
    pub repeats: u64,

    /// How many bytes of assistant text the abort is reporting.
    ///
    /// Both lanes (content and thinking) counted. On the streaming arm
    /// these are the same bytes a host replaying the per-delta
    /// observers has seen — the aborting delta was never dispatched. On
    /// the non-streaming arm no delta observers fire at all, and the
    /// figure is the rejected completion's full text length: what the
    /// guard examined, not what any observer stream delivered. The
    /// composite arm — the streaming attempts died on transport and
    /// the completed non-streaming fallback was refused — reports the
    /// fallback's own figure, zero: the verdict speaks for the refused
    /// completion (whose observers never fired), and the dead
    /// streaming attempt's dispatched tally belongs to a different
    /// generation.
    pub partial_text_bytes: u64,
}

/// Context for [`LoopObserver::on_model_switched`](crate::observer::LoopObserver::on_model_switched).
///
/// Emitted when the model is hot-swapped via
/// [`BareLoop::switch_model`](crate::engine::BareLoop::switch_model).
/// Carries the previous and new model identifiers.
#[derive(Debug, Clone)]
pub struct ModelSwitchedContext {
    /// Model identifier before the switch.
    ///
    /// The model the session was using up to the point of the hot-swap, so
    /// observers can log or revert the transition.
    pub from: String,

    /// Model identifier after the switch.
    ///
    /// The model that will handle subsequent requests, which may differ in
    /// capability or cost from the previous one.
    pub to: String,
}

/// Context for
/// [`LoopObserver::on_tool_surface_changed`](crate::observer::LoopObserver::on_tool_surface_changed).
///
/// Emitted at the turn seam when the registry's tool set moved since
/// the last turn the engine observed — a tool registered, removed, or
/// overwritten in place at runtime through a shared registry. The name
/// lists partition the change by shape: `added` and `removed` are the
/// set difference of the advertised surface, `changed` holds names
/// whose schema was overwritten without leaving the surface (same
/// name, different advertised schema); `version` is the registry's
/// monotonic mutation counter at the observation, so observers can
/// order reports across a session.
#[derive(Debug, Clone)]
pub struct ToolSurfaceContext {
    /// The registry's mutation counter at this observation.
    ///
    /// Monotonic across the registry's lifetime; two reports compare
    /// by it even when turns interleave.
    pub version: u64,

    /// Names that entered the advertised surface since the last
    /// observation.
    ///
    /// Sorted; empty when the change was removals or overwrites only.
    pub added: Vec<String>,

    /// Names that left the advertised surface since the last
    /// observation.
    ///
    /// Sorted; empty when the change was additions or overwrites only.
    pub removed: Vec<String>,

    /// Names whose advertised schema changed in place since the last
    /// observation.
    ///
    /// Sorted; an overwrite under the same name enters here — the name
    /// never left the surface, so a consumer re-syncing from this
    /// event re-reads exactly these tools. Empty when the change was
    /// pure additions and removals.
    pub changed: Vec<String>,
}

/// Context for [`LoopObserver::on_loop_detected`](crate::observer::LoopObserver::on_loop_detected).
///
/// Describes the repeating tool pattern and how many times it
/// was observed.
#[derive(Debug, Clone)]
pub struct LoopDetectedContext {
    /// Description of the repeating tool pattern.
    ///
    /// Human-readable summary of the tool operation(s) that were
    /// detected as repeating.
    pub pattern: String,

    /// Number of times the pattern was observed.
    ///
    /// Counts consecutive repetitions of the same tool operation
    /// with the same result hash.
    pub repetitions: usize,
}

/// Context for [`LoopObserver::on_convergence_detected`](crate::observer::LoopObserver::on_convergence_detected).
///
/// Carries the configured action string (e.g. `"stop"`, `"warn"`,
/// `"compact"`) determined by the detection policy.
#[derive(Debug, Clone)]
pub struct ConvergenceDetectedContext {
    /// Configured action to take (e.g. `"stop"`, `"warn"`, `"compact"`).
    ///
    /// Determined by the convergence detection policy configuration.
    /// `"stop"` halts the loop, `"warn"` logs and continues,
    /// `"compact"` triggers context compaction.
    pub action: String,
}
