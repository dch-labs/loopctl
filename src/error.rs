//! Error types for the agent framework.
//!
//! Every agent operation returns `Result<T, [LoopError]>`, and this
//! module defines the single unified error enum that carries structured
//! context for each failure mode. The variants are fine-grained enough
//! for callers to match on and recover programmatically
//! (see [`LoopError::is_recoverable`]), while still producing
//! human-readable messages via the [`thiserror`] `#[error(...)]`
//! attributes.
//!
//! # Provided Types
//!
//! - **[`LoopError`]** — The sole error enum for the framework. Each
//!   variant wraps the relevant context (tool names, token counts,
//!   phase identifiers) so that diagnostics are precise without
//!   requiring callers to parse free-form strings.
//!
//! # Quick Start
//!
//! ```
//! use loopctl::error::LoopError;
//!
//! fn run_tool(tool: &str, available: &[&str]) -> Result<String, LoopError> {
//!     if !available.contains(&tool) {
//!         return Err(LoopError::tool_not_found(tool, available));
//!     }
//!     // invoke the tool
//!     Ok("done".into())
//! }
//!
//! fn main() {
//!     match run_tool("search", &["read", "write"]) {
//!         Ok(_) => println!("succeeded"),
//!         Err(LoopError::ToolNotFound { tool, .. }) => {
//!             eprintln!("unknown tool: {tool}");
//!         }
//!         Err(e) => println!("other error: {e}"),
//!     }
//! # }
//! ```

/// Unified error type for the agent framework.
///
/// All agent operations return `Result<T, LoopError>`. Each variant
/// carries structured context to aid debugging, logging, and
/// programmatic error recovery. Use [`LoopError::is_recoverable`]
/// to decide whether a retry is feasible, or match on specific
/// variants when you need targeted handling (e.g.
/// [`LoopError::Cancelled`] to distinguish user-initiated
/// cancellation from fatal failures).
///
/// # Variants
///
/// - [`ToolNotFound`](LoopError::ToolNotFound) — The requested tool
///   is not registered in the tool registry.
/// - [`ToolExecution`](LoopError::ToolExecution) — A registered tool
///   was invoked but returned an error during execution.
/// - [`InvalidInput`](LoopError::InvalidInput) — The caller provided
///   malformed or semantically invalid input.
/// - [`Api`](LoopError::Api) — An upstream LLM provider or HTTP API
///   returned an error response.
/// - [`MaxTurnsExceeded`](LoopError::MaxTurnsExceeded) — The agent
///   hit its configured turn limit without completing.
/// - [`ContextExceeded`](LoopError::ContextExceeded) — Token usage
///   overflowed the model's context window and compaction could not
///   recover.
/// - [`CompactionFailed`](LoopError::CompactionFailed) — A compaction
///   pass was attempted and the compactor errored; the cause rides
///   the variant.
/// - [`CompactionStalled`](LoopError::CompactionStalled) — Compaction
///   made no progress on this conversation.
/// - [`BudgetExhausted`](LoopError::BudgetExhausted) — A budget line
///   was crossed; the gate refused the next model request.
/// - [`LockPoisoned`](LoopError::LockPoisoned) — A mutex protecting a
///   multi-field state machine (fallback, detection, rate limiting) was
///   found poisoned; the state may be desynchronised and must not be
///   used.
/// - [`PhaseFailed`](LoopError::PhaseFailed) — A named pipeline
///   phase (e.g. "reflection", "compaction") failed.
/// - [`Memory`](LoopError::Memory) — A memory
///   store/retrieve/consolidate operation failed.
/// - [`Reflection`](LoopError::Reflection) — The self-correction /
///   reflection cycle encountered an error.
/// - [`Cancelled`](LoopError::Cancelled) — The user or a shutdown
///   signal cancelled the session.
/// - [`LoopDetected`](LoopError::LoopDetected) — The agent was
///   caught repeating the same operation without making progress.
/// - [`ToolLimitReached`](LoopError::ToolLimitReached) — The
///   session or turn exceeded its tool-call budget.
/// - [`StreamError`](LoopError::StreamError) — An error occurred
///   while processing a streaming response from the LLM.
/// - [`Config`](LoopError::Config) — Configuration validation
///   failed (missing fields, invalid values).
/// - [`RateLimitEscalation`](LoopError::RateLimitEscalation) —
///   Rate-limit retries on the current model were exhausted and the
///   engine escalated to the model circuit breaker.
/// - [`Internal`](LoopError::Internal) — A catch-all for unexpected
///   or infrastructure-level errors.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub enum LoopError {
    /// A tool was not found in the registry.
    ///
    /// Returned when the agent (or a caller) requests a tool by name
    /// that has not been registered. The error carries both the
    /// requested name and a formatted list of available tools so the
    /// caller can suggest alternatives. Construct with
    /// [`tool_not_found`](LoopError::tool_not_found).
    #[error("Tool not found: {tool}. Available: {available}")]
    ToolNotFound {
        /// The name of the requested tool.
        ///
        /// Preserved verbatim — no lowercasing or trimming is applied —
        /// so the caller can display exactly what the agent asked for,
        /// useful for case-sensitivity debugging.
        tool: String,

        /// Human-readable list of registered tool names.
        ///
        /// Formatted as a comma-separated string, capped at ten names
        /// with a trailing "… and N more" summary for large registries.
        /// Built by [`tool_not_found`](LoopError::tool_not_found).
        available: String,
    },

    /// Tool execution failed.
    ///
    /// The tool was found and invoked, but the tool's internal logic
    /// returned an error. Recoverable — the agent may retry
    /// with different inputs or fall back to another tool. See
    /// [`is_recoverable`](LoopError::is_recoverable).
    #[error("Tool execution error: {tool}: {message}")]
    ToolExecution {
        /// Name of the tool that failed.
        ///
        /// Matches the key used when registering the tool in the
        /// [`ToolRegistry`](crate::tool::ToolRegistry), so callers can
        /// correlate the failure with a specific implementation.
        tool: String,

        /// Description of the execution failure.
        ///
        /// The free-form message returned by the tool itself — typically
        /// its `Err` rendering, or a wrapped IO/panic message. Use this
        /// for logging and user-facing diagnostics.
        message: String,
    },

    /// Invalid input was provided to a tool or agent.
    ///
    /// The caller supplied input that failed validation — for example,
    /// a malformed JSON parameter, an out-of-range integer, or a
    /// semantically meaningless prompt. This variant is **not**
    /// considered recoverable by
    /// [`is_recoverable`](LoopError::is_recoverable) because
    /// retrying the same input will produce the same result.
    #[error("Invalid input: {0}")]
    InvalidInput(
        /// Description of the invalid input.
        ///
        /// Names the field or argument that failed validation and
        /// explains the constraint, for example `"parameter 'count'
        /// must be non-negative"`. Rendering is stable enough for
        /// log grep.
        String,
    ),

    /// An API call failed (e.g. LLM provider error).
    ///
    /// Wraps errors returned by upstream services — HTTP status codes,
    /// rate-limit responses, authentication failures, or network
    /// timeouts. This variant is *recoverable*; the framework may
    /// retry with exponential back-off.
    #[error("API error: {0}")]
    Api(
        /// Upstream error message or status description.
        ///
        /// The provider's own error text, or a short rendering of the
        /// HTTP status and body. Suitable for logging and for
        /// surfacing to the caller when a retry strategy is being
        /// chosen.
        String,
    ),

    /// Every configured fallback model has failed.
    ///
    /// Returned when the circuit breaker is open, its entire fallback
    /// chain is exhausted, and the recovery cooldown has not yet
    /// elapsed. The engine fails the turn with this error rather than
    /// silently retreating to the known-bad primary; once the cooldown
    /// elapses, the next turn probes the primary instead of failing
    /// again. A manager with no configured chain never produces it.
    #[error("all fallback models exhausted")]
    FallbackExhausted,

    /// The agent exceeded its maximum number of turns.
    ///
    /// The agent loop terminated because `max_turns` was reached. If
    /// this is unexpected, increase the limit in the configuration or
    /// investigate why the agent is not converging.
    #[error("Max turns exceeded: {max}")]
    MaxTurnsExceeded {
        /// The configured maximum turn count.
        ///
        /// Reflects the value supplied via
        /// [`RunConfig::max_turns`](crate::engine::RunConfig::max_turns)
        /// (or its default) when the run was started, so the caller can
        /// decide whether to raise the limit and retry.
        max: usize,
    },

    /// Context window exceeded and could not be recovered via
    /// compaction.
    ///
    /// The agent's conversation history grew beyond the model's
    /// context window and auto-compaction (or an emergency compaction
    /// pass) failed to bring it back under the limit. The `used` and
    /// `limit` fields give precise token counts for diagnostics,
    /// except on the provider-refusal path — a backend that rejected
    /// an oversized prompt after the engine's own estimate fit —
    /// where `used` is floored just above `limit`: the provider
    /// declared the request unfittable, so the pair never reads as
    /// fitting.
    #[error("Context window exceeded: used {used} of {limit} tokens")]
    ContextExceeded {
        /// Number of tokens consumed when the limit was exceeded.
        ///
        /// A payload-comparable estimate: the history plus what rides the
        /// request — the system prompt, tool schemas, and any reserved
        /// transient budget. Pair with `limit` to report utilization to
        /// the caller. On the provider-refusal path this is the window
        /// plus one whenever the engine's own estimate sat under it.
        used: u64,

        /// The token budget that was exceeded.
        ///
        /// The model's context window (from
        /// [`SessionConfig::context_window`](crate::config::SessionConfig::context_window))
        /// — the unfit-pass arm always carries the configured window. A
        /// compaction that cannot shrink the conversation fails as
        /// [`CompactionStalled`](LoopError::CompactionStalled) with
        /// the measured figure instead, never as this variant. Pair
        /// with `used` to report utilization to the caller.
        limit: u64,
    },

    /// A compaction pass was attempted and failed.
    ///
    /// The configured compactor ran and errored — a summarizer
    /// transport failure, a timeout, an unusable summary — so the run
    /// ends here. The `cause` field carries the compactor's own error
    /// text verbatim, so a host without a tracing subscriber still
    /// learns why the pass died instead of reading the failure as an
    /// over-window request; `used` and `limit` keep the
    /// [`ContextExceeded`](LoopError::ContextExceeded) payload pair
    /// (the conversation's size and the window it had to fit).
    ///
    /// Recoverable, like `ContextExceeded`: the failure may be
    /// transient, and a retry re-attempts the pass — the failed run's
    /// coherent prefix is salvaged into history, so the retry continues
    /// the conversation instead of restarting from the pre-run state.
    /// Constructed by the engine from the
    /// [`ContextOverflow`](crate::compact::types::ContextOverflow)
    /// the manager returns when `compactor_error` is set.
    #[error("Compaction failed: {cause} (used {used} of {limit} tokens)")]
    CompactionFailed {
        /// Number of tokens the conversation occupied when the pass failed.
        ///
        /// The payload-comparable estimate the pass ran against —
        /// pair with `limit` for utilization reporting, as in
        /// [`ContextExceeded`](LoopError::ContextExceeded).
        used: u64,

        /// The context window the pass was compacting toward.
        ///
        /// The manager's configured window, the same figure
        /// [`ContextExceeded`](LoopError::ContextExceeded) would have
        /// carried for this conversation.
        limit: u64,

        /// The compactor's own error text.
        ///
        /// Verbatim from the failing stage — for the default chain,
        /// the failing tier's message (for example a QA summarizer
        /// transport error) — so the real cause reaches hosts that
        /// install no tracing subscriber.
        cause: String,
    },

    /// Compaction made no progress on this conversation.
    ///
    /// The machine's no-progress guard: a compaction feed reported a
    /// post-pass size at or above the pre-pass size, so re-compacting
    /// cannot shrink the conversation past the line that triggered the
    /// pass. Distinguishable from a genuine over-window
    /// refusal ([`ContextExceeded`](LoopError::ContextExceeded)) by
    /// variant, and deliberately claims no token limit at all — the
    /// pre-fix wording ("used N of N tokens") misread a stall as a
    /// budget. Not recoverable: the measurement is the evidence that
    /// retrying the same compactor changes nothing.
    #[error(
        "Compaction made no progress at {used} tokens: the configured compactor cannot shrink this conversation further"
    )]
    CompactionStalled {
        /// The post-pass token count that did not shrink.
        ///
        /// The driver's measured payload estimate after the pass —
        /// equal to (or above) the pre-pass measurement that triggered
        /// the guard.
        used: u64,
    },

    /// A budget line was crossed, refusing the next model request.
    ///
    /// The run's spend reached a configured hard ceiling, and the
    /// budget gate refused the request before it was sent. Not
    /// recoverable: more spend is
    /// exactly what the line exists to prevent, so a retry with the
    /// same inputs would repeat the refusal. The dimension names
    /// which line (tokens, turns, wall-clock, or usd); `spent` and
    /// `limit` carry the numbers for diagnostics and reporting, in the
    /// dimension's own unit — plain counts for tokens and turns,
    /// milliseconds for wall-clock, micro-dollars for usd.
    #[error("Budget exhausted: {dimension} spent {spent} of {limit}")]
    BudgetExhausted {
        /// The budget line that was crossed.
        ///
        /// Tokens, turns, or wall-clock — the one vocabulary every
        /// budget surface shares.
        dimension: crate::budget::BudgetDimension,

        /// The spend at the refusal.
        ///
        /// Tokens or turns counted, or elapsed milliseconds when the
        /// dimension is wall-clock.
        spent: u64,

        /// The hard ceiling that was crossed.
        ///
        /// The configured limit, not the derived soft line — the
        /// number the operator set.
        limit: u64,
    },

    /// A mutex protecting multi-field state with cross-field invariants
    /// was found poisoned on lock acquisition.
    ///
    /// Returned by the detection, fallback, and rate-limit subsystems
    /// when a panic left their protected state machine potentially
    /// desynchronised. The caller must not continue as if the state
    /// were consistent.
    ///
    /// Not recoverable: poison does not clear on retry — the only safe
    /// response is to surface the error (and, for a long-running host,
    /// restart the affected subsystem).
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::error::LoopError;
    ///
    /// let err = LoopError::LockPoisoned {
    ///     what: "fallback".to_string(),
    /// };
    /// assert!(!err.is_recoverable());
    /// assert!(err.to_string().contains("fallback"));
    /// ```
    #[error("Lock poisoned: {what}")]
    LockPoisoned {
        /// Which subsystem's lock was poisoned.
        ///
        /// One of a closed set of labels — `"fallback"`,
        /// `"convergence_detector"`, `"detection_stats"`,
        /// `"rate_limit_bucket"` — produced by
        /// [`from_poison`] at every
        /// construction site. Match or log it to identify which state
        /// machine is unusable. A `String` rather than `&'static str`
        /// so the enum round-trips through serde for machine
        /// checkpointing.
        what: String,
    },

    /// A phase in the execution pipeline failed.
    ///
    /// The framework processes turns through a sequence of named
    /// phases (e.g. `"pre_process"`, `"reflection"`,
    /// `"post_process"`). When a phase fails, it is wrapped in this
    /// variant so callers can identify exactly *which* stage broke
    /// without parsing error messages.
    #[error("Phase '{phase}' failed: {message}")]
    PhaseFailed {
        /// Name of the phase that failed.
        ///
        /// One of the framework's well-known phase identifiers, such as
        /// `"pre_process"`, `"reflection"`, or `"post_process"`. Callers
        /// can match on this to apply phase-specific recovery.
        phase: String,

        /// Description of the phase failure.
        ///
        /// Free-form detail supplied by the failing phase — usually the
        /// underlying error rendered to a string. Suitable for logs and
        /// user-facing diagnostics.
        message: String,
    },

    /// Memory operation failed (store, retrieve, consolidate).
    ///
    /// Wraps errors from the memory backend — for example a database
    /// connection failure, a serialization error, or a capacity limit
    /// reached in the backing store.
    #[error("Memory error: {0}")]
    Memory(
        /// Description of the memory-backend failure.
        ///
        /// Captures the underlying store error — a database connection
        /// failure, a serialization fault, or a capacity limit reached
        /// in the backing store — rendered as a short diagnostic.
        String,
    ),

    /// Reflection / self-correction cycle failed.
    ///
    /// The agent attempted to reflect on a failure and produce a
    /// correction but the reflection logic itself errored. This
    /// variant is *recoverable* — the framework may retry the
    /// reflection or fall back to a simpler strategy.
    #[error("Reflection error: {0}")]
    Reflection(
        /// Description of the reflection failure.
        ///
        /// Free-form detail from the reflection phase — typically the
        /// underlying error message or a note on which correction
        /// strategy was abandoned. Use this for logging.
        String,
    ),

    /// The agent was cancelled by the user or a shutdown signal.
    ///
    /// A *clean* termination, not a failure. Check for this
    /// variant with [`LoopError::is_cancelled`] to avoid logging it
    /// as an error. The agent may have partial results available in
    /// its state.
    #[error("Agent cancelled")]
    Cancelled,

    /// A loop was detected — the agent is repeating the same
    /// operation.
    ///
    /// The framework monitors for repeated identical tool calls or
    /// state transitions. When a loop is detected, the agent is
    /// halted to prevent wasting tokens and API credits. The
    /// `message` field describes the detected pattern.
    #[error("Loop detected: {message}")]
    LoopDetected {
        /// Description of the detected loop.
        ///
        /// A human-readable summary of the repeated pattern, for
        /// example `"Tool Read called 5 times with identical
        /// arguments"`. Use this to explain to the caller why the agent
        /// was halted.
        message: String,
    },

    /// A convergence checkpoint asked for user guidance.
    ///
    /// Produced when the detection config's `on_converge` is
    /// [`AskUser`](crate::detection::ConvergenceAction::AskUser) and the agent
    /// converged: the engine has no interactive channel, so it
    /// terminates the run with this typed signal instead of a loop
    /// error — the host decides whether to re-prompt, adjust the task,
    /// or surface the question to a UI.
    #[error("user input required: {message}")]
    UserInputRequired {
        /// Description of the convergence that triggered the ask.
        ///
        /// A human-readable summary of the converged pattern, for the
        /// host to show alongside its own ask affordance.
        message: String,
    },

    /// The tool call limit was reached for the current session or
    /// turn.
    ///
    /// Some deployments cap the number of tool invocations per turn
    /// or per session to control cost and latency. When the cap is
    /// hit, this variant is returned so the caller can decide whether
    /// to increase the limit or accept the partial result.
    #[error("Tool limit reached: {message}")]
    ToolLimitReached {
        /// Description of the limit reached.
        ///
        /// Names the scope (session or turn) and the cap that was hit,
        /// for example `"Session tool limit of 100 reached"`. The caller
        /// can use this to decide between raising the limit and
        /// accepting the partial result.
        message: String,
    },

    /// Tool recovery exhausted the configured retry ceiling.
    ///
    /// The driver retries failed tool calls under the control of the
    /// configured [`RecoveryStrategy`](crate::reflection::RecoveryStrategy):
    /// each time a tool returns an error, the strategy decides whether to
    /// retry, surface the error softly, or give up. To stop a misbehaving
    /// strategy that always returns `Retry` from looping forever, the driver
    /// enforces a hard ceiling (`MAX_RECOVERY_ATTEMPTS` on [`BareLoop`]) and
    /// surfaces this variant when a strategy keeps requesting retries past it.
    ///
    /// A well-behaved strategy will give up before the ceiling fires, so this
    /// variant reaching the host usually means either the strategy is
    /// misconfigured, the tool is genuinely broken in a way no correction can
    /// fix, or the ceiling is set too low for the tool's expected flakiness.
    /// The run terminates on this error — partial tool results from sibling
    /// calls in the same batch are discarded, matching the sequential path's
    /// "first hard error wins" semantics.
    ///
    /// [`BareLoop`]: crate::engine::BareLoop
    #[error("Tool recovery exhausted after {attempts} attempts: {tool}")]
    ToolRecoveryExhausted {
        /// The name of the tool that exhausted its retry budget, as it
        /// appeared in the original [`ToolCall`](crate::engine::ToolCall).
        ///
        /// Carried verbatim (not the post-correction name) so a host can
        /// correlate the failure back to the exact call the model made,
        /// even if a correction changed the tool name mid-recovery.
        tool: String,

        /// The number of attempts made when the ceiling tripped, counting the
        /// original call as attempt 0.
        ///
        /// For the default ceiling of 5 this is `6`: the original call is
        /// attempt 0, retries run at attempts 1 through 5, and the check
        /// `attempt > MAX_RECOVERY_ATTEMPTS` fires on the 6th. This is *total*
        /// calls made (original + retries), not the retry count alone — use
        /// `attempts.saturating_sub(1)` if you need the number of retries.
        attempts: u32,
    },

    /// A stream error occurred during response processing.
    ///
    /// Streaming responses from the LLM provider may fail mid-stream
    /// (network drop, server error, malformed SSE event). This
    /// variant captures the point of failure so the caller can decide
    /// whether to retry from the last complete message.
    #[error("Stream error: {0}")]
    StreamError(
        /// Description of the streaming failure.
        ///
        /// Covers the common mid-stream failure modes — network drops,
        /// malformed server-sent events, provider timeouts — rendered
        /// as a short diagnostic string. The caller may use it to
        /// decide whether to resume from the last complete message.
        String,
    ),

    /// The repetition guard aborted a degenerate generation loop.
    ///
    /// One byte window of the assistant text repeated verbatim for
    /// enough consecutive times, or one character ran past the guard's
    /// runaway line — the shape of a model stuck in a repetition
    /// attractor, decoding cheaply toward the provider's output cap.
    /// The stream ends at the abort with the partial text delivered so
    /// far visible through the per-delta observers; the
    /// paired [`on_repetition_detected`](crate::observer::LoopObserver::on_repetition_detected)
    /// event carries the same verdict for observability. The abort
    /// counts as a model failure for the fallback breaker — a model
    /// that loops is an unhealthy model — so a configured fallback
    /// model takes the next attempt. Recoverable by host policy: a
    /// retry re-samples the generation (optionally with sampling
    /// penalties or a tighter completion budget set on the client), and
    /// the degenerate message was never committed to the conversation.
    #[error("Repetition loop detected: {period_bytes}-byte window repeated {repeats} times")]
    RepetitionDetected {
        /// The repeating window's length, in bytes.
        ///
        /// The smallest qualifying period at detection time, bounded by
        /// the guard's
        /// [`min_period_bytes`](crate::stream::repetition::RepetitionGuardConfig::min_period_bytes);
        /// for a single-character runaway, the character's UTF-8 length
        /// instead — under the default floor of 48, a `period_bytes` of
        /// one to four names a run; a floor of four or less cannot tell
        /// the two shapes apart by this field alone.
        period_bytes: u64,

        /// The consecutive verbatim copies that triggered the abort.
        ///
        /// The verdict threshold
        /// ([`min_repeats`](crate::stream::repetition::RepetitionGuardConfig::min_repeats)),
        /// not a census of how far the loop ran; for a single-character
        /// runaway, the copies it took to reach the line.
        repeats: u64,

        /// The rejected attempt's reported usage, when it carried one.
        ///
        /// A completed response the guard refused still spent its
        /// tokens: the completed non-streaming fallback carries the
        /// provider's usage report here, while a stream aborted
        /// mid-flight usually has none to carry. Booked by the engine
        /// against the budget gate and the failed turn's record before
        /// the error propagates, so a rejected attempt's real spend is
        /// never silently dropped.
        usage: Option<crate::stream::Usage>,
    },

    /// The completion ended at the output limit with no visible text
    /// while the anchored context figure showed room.
    ///
    /// The length-cut salvage's honest reading when ground truth
    /// refutes the over-full one: a usage report anchored the context
    /// figure well below the window, so an empty truncated completion
    /// was not a context with no generation room — it was an output
    /// budget too small for the answer (or a degenerate generation the
    /// repetition guard did not catch). The run ends without
    /// compacting: destroying history the window still comfortably
    /// fits would trade real conversation for a wrong diagnosis.
    /// Recoverable by host policy — raise the client's completion
    /// budget (`max_tokens`) or retry the turn.
    #[error(
        "completion ended at the output limit with no visible text while the context \
         had room: used {used} of {limit} tokens"
    )]
    LengthCutNoOutput {
        /// The anchored context figure at the failure.
        ///
        /// The usage-anchored estimate of the conversation — the figure
        /// the compaction trigger would have acted on — deliberately
        /// not floored: it sits below `limit` by construction, and the
        /// pair reports the utilization the engine actually measured.
        used: u64,

        /// The context window the figure was measured against.
        ///
        /// The run's resolved window (the disclosed or declared
        /// denominator), for utilization reporting.
        limit: u64,
    },

    /// Configuration error (invalid settings, missing required
    /// fields).
    ///
    /// Raised during agent initialisation when the provided
    /// configuration fails validation — for example `max_turns == 0`,
    /// an empty model string, or a negative threshold. Fix the
    /// configuration and retry.
    #[error("Configuration error: {0}")]
    Config(
        /// Description of the configuration problem.
        ///
        /// Names the offending field and the constraint it violated,
        /// for example `"max_turns must be > 0"` or `"model must be
        /// non-empty"`. Use this to guide the caller toward the exact
        /// setting to fix.
        String,
    ),

    /// A generic internal error.
    ///
    /// Catch-all variant for errors that don't fit a more specific
    /// category. Prefer a more specific variant when possible; use
    /// this only for truly unexpected conditions (e.g. a poisoned
    /// mutex, an allocation failure).
    #[error("{0}")]
    Internal(
        /// Description of the internal error.
        ///
        /// A catch-all diagnostic for conditions that do not fit a more
        /// specific variant — poisoned mutexes, allocation failures,
        /// or invariant violations. Prefer a more specific variant
        /// wherever possible.
        String,
    ),

    /// Rate-limit retries on the current model were exhausted.
    ///
    /// The stream handler honored the provider's `Retry-After` up to the
    /// configured `fallback_after_retries` ceiling and could not make
    /// progress on this model. The engine feeds this into the model
    /// circuit breaker so a subsequent turn can route to a fallback model.
    /// Recoverable — the failure is model-scoped, not a permanent fault.
    #[error("Rate-limit escalation after {attempts} retries (retry-after {retry_after:?})")]
    RateLimitEscalation {
        /// Number of rate-limit retries honored before escalating.
        ///
        /// Counts the 429/529 responses the stream handler retried
        /// (honoring the provider's `Retry-After`) before giving up on
        /// the current model and handing control to the circuit breaker.
        attempts: u32,

        /// Last server-advised `Retry-After` hint, after clamping.
        ///
        /// Preserved for diagnostics and back-off tuning. `None` when
        /// the provider sent no header on the final rate-limited
        /// response.
        retry_after: Option<std::time::Duration>,
    },

    /// The provider paused the turn and expects a continuation this
    /// engine does not issue.
    ///
    /// Anthropic's `pause_turn` with server tools: the turn came back
    /// with the blocks the provider ran and a stop reason asking for
    /// another request carrying them. The engine stops the run here
    /// rather than completing on a partial answer that reads as whole,
    /// and a host that wants the turn continued drives that request itself
    /// from [`request`](Self::PausedTurn::request) — what the paused call
    /// sent, transient context, tool surface and provider tools included —
    /// beside [`response`](Self::PausedTurn::response), the message the
    /// provider returned, server-tool blocks and all, exactly as the
    /// observer-facing turn would have carried it. The provider was already
    /// billed for the tokens it reported, so `usage` carries them and the
    /// failed turn's end event counts them. Distinct from
    /// [`Config`](Self::Config) so a host can match it without parsing
    /// prose, and paired with
    /// [`StreamStopReason::PauseTurn`](crate::stream::StreamStopReason::PauseTurn)
    /// on the observers' turn-end event.
    ///
    /// This variant carries the conversation: the response's text and
    /// blocks, and the request's messages and system prompt — retrieved
    /// memory and transient policy context included. `Display` prints the
    /// message alone and `Debug` prints both payloads by their shape
    /// ([`PausedResponse`] and [`SentRequest`](crate::api::SentRequest) keep
    /// their content out of a log line), while serializing the error writes
    /// the payloads whole, so
    /// a serialized paused turn belongs only in a sink as trusted as the
    /// conversation it holds.
    #[error(
        "the provider paused the turn and expects a continuation this engine does not issue: {message}"
    )]
    PausedTurn {
        /// Why the run stopped, and what a continuation needs.
        ///
        /// Names the stop reason and the request a host continuing the
        /// turn would send, so a host reading only the error knows what
        /// it would have to do.
        message: String,

        /// The response the provider paused on, as it assembled it.
        ///
        /// The message the run would have committed as the turn's answer:
        /// its text, and the server-tool blocks a continuation must carry
        /// back in the history. Held here because the run ends before the
        /// message reaches the machine's history, so this is the only place
        /// a host reading the error finds what it is asked to continue
        /// from — the engine still issues no continuation. Read through
        /// [`Deref`](std::ops::Deref) like the message it is; its `Debug`
        /// prints the shape alone, so a logged error does not carry the
        /// text the turn was paused on.
        response: PausedResponse,

        /// The tokens the paused turn was billed for, when the provider
        /// reported any.
        ///
        /// `None` on a provider that omits usage from the response shape.
        /// Carried so the run's accounting is not lost with the turn: the
        /// failed-turn event reports it, and a host that continues the
        /// turn itself can count it against the same budget.
        usage: Option<crate::stream::Usage>,

        /// The request that produced the paused response, as it was sent.
        ///
        /// The conversation after the transient contributors and retrieved
        /// memory were folded in, the system prompt, the tool surface the
        /// turn advertised, the model the call was served as, the thinking
        /// effort, the provider-native tools, and the two options that
        /// reshape that surface — carried because rebuilding any of them
        /// from the current inputs can omit policy context or select a
        /// different surface, and a continuation is only a continuation of
        /// the request the provider actually paused on. Its `Debug` prints
        /// the snapshot's shape and none of its content.
        request: Box<crate::api::SentRequest>,
    },

    /// A memory backend refused an operation because another writer
    /// holds its lock, and the wait for it ran out.
    ///
    /// Contention, not damage: the store is intact and the same
    /// operation succeeds once the other writer lets go. A host that
    /// retries with backoff matches this variant where it would parse
    /// [`Memory`](Self::Memory)'s text otherwise; the engine itself
    /// treats it like any memory failure, since whether a retry is in
    /// order depends on what the host was doing.
    #[error("memory backend busy: {backend}")]
    MemoryBusy {
        /// The backend that was contended, by its crate's name for it.
        ///
        /// `"loopctl-sqlite"` today — the one backend that can refuse
        /// for contention; the field says which store a retry should
        /// address when more than one is in play.
        backend: String,
    },
}

/// The response a paused turn came back with: readable, never printed.
///
/// What [`LoopError::PausedTurn`] hands a host to continue from — the
/// message the provider returned, server-tool blocks and all, exactly as the
/// observer-facing turn would have carried it. It is a newtype around the
/// message so that one thing can differ: its `Debug` prints the message's
/// shape, where the message's own prints every part it holds. A paused
/// turn's content is the conversation, and a `{:?}` of the error is what
/// ends up in a log; a host reads the message through `Deref`, and hands it
/// on by serializing the error, which writes it whole.
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct PausedResponse(Box<crate::message::Message>);

impl PausedResponse {
    /// Wrap `message` as the response a paused turn came back with.
    ///
    /// The one way the crate builds it, beside the error that carries it: the
    /// turn hands the message it assembled over as it stands, and a host
    /// reads it back through `Deref`.
    #[must_use]
    pub fn new(message: crate::message::Message) -> Self {
        Self(Box::new(message))
    }
}

impl std::ops::Deref for PausedResponse {
    type Target = crate::message::Message;

    /// The message the provider paused on, as the turn assembled it.
    ///
    /// The whole of what a host continuing the turn sends back: the text,
    /// and the server-tool blocks the next request carries.
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::fmt::Debug for PausedResponse {
    /// Prints the response's shape, never its content.
    ///
    /// The role and how many parts the message holds — enough to tell an
    /// empty answer from a turn of server-tool blocks in a log line, and
    /// never the text those parts carry. A host that wants the message in a
    /// log has asked for the conversation to be in the log, which is what
    /// `Deref` and serialization are for.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PausedResponse(<{:?} message: {} parts>)",
            self.0.role,
            self.0.parts.len()
        )
    }
}

impl LoopError {
    /// Create a tool-not-found error with a list of available tools.
    ///
    /// Called by the tool registry when a requested tool name does not
    /// match any registered implementation. Produces a human-readable
    /// list of available tools, capped at ten names with a trailing
    /// summary for large registries.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::error::LoopError;
    ///
    /// let err = LoopError::tool_not_found("search", &["read", "write", "delete"]);
    /// assert!(matches!(err, LoopError::ToolNotFound { .. }));
    /// ```
    pub fn tool_not_found(tool: impl Into<String>, available: &[&str]) -> Self {
        let tool = tool.into();
        let available_str = if available.is_empty() {
            String::from("none registered")
        } else if available.len() <= 10 {
            available.join(", ")
        } else {
            let count = available.len().saturating_sub(10);
            format!(
                "{}... (and {count} more)",
                available
                    .iter()
                    .take(10)
                    .copied()
                    .collect::<Vec<_>>()
                    .join(", "),
            )
        };
        Self::ToolNotFound {
            tool,
            available: available_str,
        }
    }

    /// Check whether this error is recoverable (the agent can retry).
    ///
    /// Returns `true` for variants where a retry with the same or
    /// modified inputs has a reasonable chance of success:
    ///
    /// - [`ToolExecution`](LoopError::ToolExecution) — the tool may
    ///   succeed on a second attempt (transient failure, rate limit,
    ///   etc.).
    /// - [`Api`](LoopError::Api) — the upstream provider may recover
    ///   (network blip, temporary overload).
    /// - [`ContextExceeded`](LoopError::ContextExceeded) —
    ///   compaction may free enough tokens for a retry.
    /// - [`CompactionFailed`](LoopError::CompactionFailed) — the
    ///   failure that killed the pass may be transient; a retry
    ///   re-attempts compaction.
    /// - [`Reflection`](LoopError::Reflection) — a second
    ///   reflection pass may produce a valid correction.
    /// - [`RepetitionDetected`](LoopError::RepetitionDetected) — the
    ///   degenerate message was never committed, and a retry
    ///   re-samples the generation (optionally with sampling
    ///   penalties or a tighter completion budget set on the client).
    /// - [`LengthCutNoOutput`](LoopError::LengthCutNoOutput) — the
    ///   anchored figure proved the conversation fits, so a retry
    ///   with a larger completion budget (or a compacted context)
    ///   has a reasonable chance of an answer.
    ///
    /// Returns `false` for all other variants (e.g. invalid input,
    /// cancel, configuration errors,
    /// [`CompactionStalled`](LoopError::CompactionStalled) — whose
    /// measured no-progress is evidence a retry changes nothing)
    /// where retrying is unlikely to help.
    #[must_use]
    pub const fn is_recoverable(&self) -> bool {
        matches!(
            self,
            Self::ToolExecution { .. }
                | Self::Api(_)
                | Self::ContextExceeded { .. }
                | Self::CompactionFailed { .. }
                | Self::Reflection(_)
                | Self::RateLimitEscalation { .. }
                | Self::RepetitionDetected { .. }
                | Self::LengthCutNoOutput { .. }
        )
    }

    /// Check whether the agent was explicitly cancelled.
    ///
    /// Returns `true` only for the [`Cancelled`](LoopError::Cancelled)
    /// variant. Use this to distinguish user-initiated cancellation
    /// from genuine failures so you can log it as `info!` rather than
    /// `error!`.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::error::LoopError;
    ///
    /// let err = LoopError::Cancelled;
    /// assert!(err.is_cancelled());
    /// ```
    #[must_use]
    pub const fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}

/// Recover a mutex guard from a `LockResult`, ignoring poison.
///
/// Use this at lock sites protecting data where a panic mid-hold
/// cannot leave the protected value in an inconsistent state (e.g. a
/// `String`, a `Vec`, a `HashMap`, or any type whose operations are
/// individually atomic with respect to the type's invariants).
///
/// Do **not** use this for locks protecting multi-field structs with
/// cross-field invariants (e.g. a state machine with `state` +
/// `failures` + `last_failure`). A panic between field updates
/// desynchronises the struct; recovering silently means continuing
/// with inconsistent state. In those cases, propagate the
/// `PoisonError` via `?` instead.
///
/// # When to use this
///
/// - `Mutex<String>` — a `.clone()` or `=` assignment is atomic.
/// - `Mutex<Vec<_>>` / `Mutex<VecDeque<_>>` / `Mutex<HashSet<_>>` —
///   Rust's collection types maintain their invariants even if an
///   individual `push`/`insert` panics.
/// - `Mutex<HashMap<_, _>>` — same; `HashMap`'s internal probing table
///   is never left half-built.
///
/// # When NOT to use this
///
/// - `Mutex<MyStruct>` where `MyStruct` has multiple fields that must
///   agree (e.g. a state machine with `state` + `failures` +
///   `last_failure`). A panic between field updates desynchronises the
///   struct; recovering silently continues with inconsistent state.
///   These propagate instead — see
///   [`LockPoisoned`](LoopError::LockPoisoned) and
///   [`from_poison`].
pub fn recover_guard<T>(result: std::sync::LockResult<T>) -> T {
    result.unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Map any lock-poison error to [`LoopError::LockPoisoned`] with the
/// given subsystem label — the propagation half of the poison policy,
/// for mutexes protecting multi-field state
/// (contrast [`recover_guard`], the recovery half for single-operation
/// data).
///
/// Used as `self.state.lock().map_err(from_poison("fallback"))?`.
pub fn from_poison<E>(what: &'static str) -> impl FnOnce(E) -> LoopError {
    move |_| LoopError::LockPoisoned {
        what: what.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tool_not_found_empty_available_says_none_registered() {
        let err = LoopError::tool_not_found("my_tool", &[]);
        assert_eq!(
            err.to_string(),
            "Tool not found: my_tool. Available: none registered"
        );
    }

    #[test]
    fn tool_not_found_up_to_10_entries_comma_joined() {
        let names: Vec<&str> = (1..=10)
            .map(|i| {
                static TOOLS: [&str; 10] = [
                    "tool_1", "tool_2", "tool_3", "tool_4", "tool_5", "tool_6", "tool_7", "tool_8",
                    "tool_9", "tool_10",
                ];
                TOOLS[i - 1]
            })
            .collect();
        let err = LoopError::tool_not_found("missing", &names);
        assert_eq!(
            err.to_string(),
            "Tool not found: missing. Available: tool_1, tool_2, tool_3, tool_4, tool_5, tool_6, tool_7, tool_8, tool_9, tool_10"
        );
    }

    #[test]
    fn tool_not_found_more_than_10_truncates_with_and_n_more() {
        let names: Vec<&str> = vec![
            "tool_1", "tool_2", "tool_3", "tool_4", "tool_5", "tool_6", "tool_7", "tool_8",
            "tool_9", "tool_10", "tool_11", "tool_12", "tool_13",
        ];
        let err = LoopError::tool_not_found("missing", &names);
        assert_eq!(
            err.to_string(),
            "Tool not found: missing. Available: tool_1, tool_2, tool_3, tool_4, tool_5, tool_6, tool_7, tool_8, tool_9, tool_10... (and 3 more)"
        );
    }

    #[test]
    fn tool_not_found_exactly_11_shows_one_more() {
        let names: Vec<&str> = vec![
            "tool_1", "tool_2", "tool_3", "tool_4", "tool_5", "tool_6", "tool_7", "tool_8",
            "tool_9", "tool_10", "tool_11",
        ];
        let err = LoopError::tool_not_found("missing", &names);
        assert_eq!(
            err.to_string(),
            "Tool not found: missing. Available: tool_1, tool_2, tool_3, tool_4, tool_5, tool_6, tool_7, tool_8, tool_9, tool_10... (and 1 more)"
        );
    }

    #[test]
    fn is_recoverable_true_for_tool_execution() {
        let err = LoopError::ToolExecution {
            tool: "cat".into(),
            message: "something went wrong".into(),
        };
        assert!(err.is_recoverable());
    }

    #[test]
    fn is_recoverable_true_for_api() {
        let err = LoopError::Api("rate limited".into());
        assert!(err.is_recoverable());
    }

    #[test]
    fn is_recoverable_true_for_compaction_failed() {
        let err = LoopError::CompactionFailed {
            used: 120,
            limit: 100,
            cause: "summarizer unavailable".to_string(),
        };
        assert!(
            err.is_recoverable(),
            "the failing pass may be transient — a retry re-attempts it"
        );
    }

    #[test]
    fn is_recoverable_false_for_compaction_stalled() {
        let err = LoopError::CompactionStalled { used: 120 };
        assert!(
            !err.is_recoverable(),
            "the measured no-progress is evidence a retry changes nothing"
        );
    }

    #[test]
    fn is_recoverable_true_for_context_exceeded() {
        let err = LoopError::ContextExceeded {
            used: 200_000,
            limit: 128_000,
        };
        assert!(err.is_recoverable());
    }

    #[test]
    fn is_recoverable_true_for_reflection() {
        let err = LoopError::Reflection("need to rethink".into());
        assert!(err.is_recoverable());
    }

    #[test]
    fn is_recoverable_true_for_rate_limit_escalation() {
        let err = LoopError::RateLimitEscalation {
            attempts: 3,
            retry_after: Some(std::time::Duration::from_secs(5)),
        };
        assert!(err.is_recoverable());
    }

    #[test]
    fn is_recoverable_false_for_tool_not_found() {
        let err = LoopError::tool_not_found("nope", &["a", "b"]);
        assert!(!err.is_recoverable());
    }

    #[test]
    fn is_recoverable_false_for_cancelled() {
        let err = LoopError::Cancelled;
        assert!(!err.is_recoverable());
    }

    #[test]
    fn recover_guard_returns_value_on_ok() {
        let mutex = std::sync::Mutex::new(42);
        let guard = recover_guard(mutex.lock());
        assert_eq!(*guard, 42);
    }

    #[test]
    fn lock_poisoned_is_not_recoverable() {
        let err = LoopError::LockPoisoned {
            what: "fallback".to_string(),
        };
        assert!(!err.is_recoverable(), "poison does not clear on retry");
    }

    #[test]
    fn lock_poisoned_display_names_subsystem() {
        let err = LoopError::LockPoisoned {
            what: "convergence_detector".to_string(),
        };
        let text = err.to_string();
        assert!(
            text.contains("convergence_detector"),
            "the subsystem label reaches the operator: {text}"
        );
    }

    #[test]
    fn from_poison_maps_to_lock_poisoned() {
        let mapped = crate::error::from_poison::<std::sync::PoisonError<()>>("rate_limit_bucket")(
            std::sync::PoisonError::new(()),
        );
        assert_eq!(
            mapped,
            LoopError::LockPoisoned {
                what: "rate_limit_bucket".to_string()
            }
        );
    }

    #[test]
    fn recover_guard_returns_guard_on_poison() {
        let mutex = std::sync::Mutex::new(42);
        // Poison the mutex by panicking while holding it.
        let handle = std::sync::Arc::new(mutex);
        let h2 = handle.clone();
        let result = std::thread::spawn(move || {
            let _guard = h2.lock().unwrap();
            panic!("intentional");
        })
        .join();
        assert!(result.is_err(), "the panicking thread should have errored");
        // The mutex is now poisoned. recover_guard must still hand back
        // the guard so the caller can use the (still-valid) inner value.
        let guard = recover_guard(handle.lock());
        assert_eq!(*guard, 42);
    }
}

#[test]
fn repetition_and_length_cut_errors_are_recoverable() {
    // Both describe an attempt whose remedy is another attempt: a resample
    // for the loop, a larger budget for the cut. A measured no-progress stall
    // stays permanent — the counter example the classifier's contract names.
    let repetition = LoopError::RepetitionDetected {
        period_bytes: 84,
        repeats: 4,
        usage: None,
    };
    let length_cut = LoopError::LengthCutNoOutput {
        used: 48_000,
        limit: 262_144,
    };
    assert!(repetition.is_recoverable());
    assert!(length_cut.is_recoverable());
    assert!(!LoopError::CompactionStalled { used: 120 }.is_recoverable());
}
