//! Context management and compaction for agent conversations.
//!
//! As conversations grow, they approach the model's context window limit.
//! Infrastructure to detect when compaction is needed and to carry it out
//! through a pluggable strategy.
//!
//! # Architecture
//!
//! The design separates when to compact from how to compact:
//!
//! 1. [`ContextManager`] monitors token usage, checks thresholds, and
//!    decides when to trigger compaction.
//! 2. [`ContextCompactor`] is the trait that defines the compaction
//!    strategy. Plug in truncation, summarization, or any custom approach.
//!
//! # Provided Compactors
//!
//! - [`TruncatingCompactor`] — drops the oldest messages, keeping the
//!   system prompt and a configurable number of recent messages. No LLM
//!   calls required.
//! - [`QaSummarizer`] — LLM-driven three-step compaction (summarize,
//!   question gaps, answer) that preserves the facts a future turn
//!   needs; requires a caller-supplied [`ApiClient`](crate::api::ApiClient)
//!   for its calls.
//! - [`StructuredSummarizer`] — LLM-driven compaction into a fixed
//!   sectioned skeleton (key facts / decisions / pending tasks / open
//!   questions) rendered from a [`SummaryTemplate`]; the same
//!   caller-supplied-client shape, one call per pass.
//!
//! Hosts with their own compaction strategy (a different summarizer
//! shape, a domain-specific reducer) implement [`ContextCompactor`]
//! against their own machinery — the trait is the whole contract.
//!
//! # Supporting Types
//!
//! - [`TokenSplitter`] — splits a conversation at turn boundaries for coherent compaction.
//! - [`RatioTokenCounter`] — a token counter dividing by per-provider preset
//!   ratios (or a host-calibrated ratio), the middle tier between the built-in
//!   heuristic counter and a vendored tokenizer.
//! - [`CompactTelemetry`] — telemetry data for compaction operations.
//! - [`CompactionOutcome`] — result of a single compaction pass.
//! - [`CompactionContext`] — input context passed to compactors.
//! - [`DemotionSink`] — receives the messages a pass removed, so eviction
//!   is a handoff rather than a discard (see [`demote`]).
//!
//! # Quick Start
//!
//! ```rust
//! use loopctl::compact::{ContextManager, TruncatingCompactor};
//! use std::sync::Arc;
//!
//! let compactor = TruncatingCompactor::new()
//!     .with_preserve_recent(4)
//!     .with_min_messages(6);
//!
//! let manager = ContextManager::new(Arc::new(compactor))
//!     .with_context_window(200_000)
//!     .with_threshold(80);
//!
//! assert_eq!(manager.context_window(), 200_000);
//! assert_eq!(manager.threshold(), 80);
//! ```
//!
//! # Integration with `BareLoop`
//!
//! The engine's [`BareLoop`](crate::engine::BareLoop) accepts an optional
//! [`ContextManager`]. When present, it checks token usage after each turn
//! and triggers compaction automatically when usage exceeds the threshold.

use crate::error::LoopError;
use crate::message::{Message, MessagePart, Role};
use std::fmt;
use std::future::Future;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub mod demote;
pub mod fallback;
pub mod qa_summarizer;
pub mod rolling;
pub mod structured_summarizer;
pub mod truncating;
pub mod types;

pub(crate) use demote::render_compaction_transcript;

/// Configuration for the standalone tool-output reclamation pass.
///
/// The prune pass is a no-LLM reclaim that runs below the compaction
/// trigger: when the context figure crosses
/// [`prune_line_pct`](Self::prune_line_pct) of the window, completed
/// tool results older than the protected tail are cleared from the
/// feed (their content replaced by a short marker) and handed to the
/// [`DemotionSink`] — reclaiming bytes in milliseconds where a
/// summarizer pass would cost model calls. Opt-in: a loop without a
/// configured prune never rewrites a tool result. The pass is
/// hook-invisible by design — it makes no model call and no state
/// transition, so `pre_compact` hooks are never consulted and cannot
/// veto a clear; a host wanting a policy gate over reclamation wraps
/// the engine's `set_prune` call in its own decision.
///
/// # Example
///
/// ```rust
/// use loopctl::compact::PruneConfig;
///
/// let config = PruneConfig::default()
///     .with_prune_line_pct(60)
///     .with_min_free_pct(10);
/// assert_eq!(config.prune_line_pct, 60);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PruneConfig {
    /// The fraction of the window that arms the pass, in percent.
    ///
    /// The pass runs when the context figure reaches this fraction —
    /// which must sit strictly below the compaction threshold, so
    /// pruning gets its chance before the summarizer is reached. The
    /// engine rejects a configuration whose line does not (an
    /// [`InvalidInput`](crate::error::LoopError::InvalidInput), never
    /// a silent clamp). Default `60` against the default `80`
    /// threshold.
    pub prune_line_pct: u16,

    /// The minimum reclaim that justifies a pass, in percent of the
    /// window.
    ///
    /// The minimum-free gate: a projection under this fraction is a
    /// no-op, so a clear that frees nothing does not churn the feed.
    /// Values above `100` are rejected by the engine's configuration
    /// surface — the clearable pool can never reach a full window
    /// while the conversation fits under it, so such a gate would
    /// disable the pass silently. Default `10`.
    pub min_free_pct: u16,

    /// The token budget of the protected tail.
    ///
    /// The newest conversation content, counted from the end, is never
    /// cleared — the active turn's context and its immediate
    /// predecessors stay verbatim whatever their class. Default
    /// `2 000` tokens, the order of a truncating pass's preserved
    /// floor.
    pub protected_tail_tokens: u64,
}

impl Default for PruneConfig {
    fn default() -> Self {
        Self {
            prune_line_pct: 60,
            min_free_pct: 10,
            protected_tail_tokens: 2_000,
        }
    }
}

impl PruneConfig {
    /// Set the arming fraction of the window, in percent.
    ///
    /// Must stay strictly below the compaction threshold — the engine
    /// validates the pairing at configuration time.
    #[must_use]
    pub fn with_prune_line_pct(mut self, pct: u16) -> Self {
        self.prune_line_pct = pct;
        self
    }

    /// Set the minimum-free gate, in percent of the window.
    ///
    /// A pass projected to reclaim less than this fraction of the
    /// window is a no-op. Values above `100` are rejected when the
    /// configuration reaches the engine — such a gate could never be
    /// satisfied.
    #[must_use]
    pub fn with_min_free_pct(mut self, pct: u16) -> Self {
        self.min_free_pct = pct;
        self
    }

    /// Set the protected tail's token budget.
    ///
    /// The newest content within this budget is never cleared.
    #[must_use]
    pub fn with_protected_tail_tokens(mut self, tokens: u64) -> Self {
        self.protected_tail_tokens = tokens;
        self
    }
}
pub use demote::{
    DemotionContext, DemotionSink, MemoryDemotionSink, NoopDemotionSink, render_evicted,
};
pub use fallback::{
    ChainBuilder, ChainReport, ChainStage, FallbackCompactor, FallbackConfig, StageOutcome,
    TerminalCapture,
};
pub use qa_summarizer::{CompactionSummary, PriorSummary, QaSummarizer, QaSummarizerConfig};
pub use rolling::{RollingCompactor, RollingConfig};
pub use structured_summarizer::{
    StructuredSummarizer, StructuredSummary, StructuredSummaryConfig, SummarySection,
    SummaryTemplate,
};
pub use truncating::{SplitResult, TokenSplitter, TruncatingCompactor};
pub use types::{
    CompactReason, CompactTelemetry, CompactionContext, CompactionOutcome, ContextOverflow,
    EnsureContextResult, PostCompactStats, PreCompactStats,
};

/// Heuristic characters-per-token divisor for the estimate.
///
/// Four is the long-standing cross-tokenizer average; hosts
/// needing accuracy install a preset [`RatioTokenCounter`] or
/// their own counter instead. Public because
/// [`ToolSchema::estimate_tokens`](crate::tool::ToolSchema::estimate_tokens)
/// shares the divisor so a schema figure and a message figure are never
/// divided differently.
pub const CHARS_PER_TOKEN: u64 = 4;

/// Per-message framing characters added to each rendered message.
///
/// Approximates role tags and separators the tokenizer counts
/// but plain text rendering omits.
const MESSAGE_OVERHEAD_CHARS: u64 = 20;

/// Strategy for estimating the token cost of a message slice.
///
/// The engine uses a token counter in two places: the driver estimates the
/// context size after each model response (to decide whether to trigger
/// compaction), and the compactor estimates the size of the compacted
/// history (to report `tokens_after` and verify progress). Both must use the
/// same counter so the before/after comparison is consistent — mixing a
/// provider's billed token count with a heuristic estimate causes
/// compaction flapping.
///
/// The default implementation, [`HeuristicTokenCounter`], uses a
/// characters-per-token ratio and is intentionally conservative (it
/// overestimates rather than underestimates). [`RatioTokenCounter`] is
/// the in-crate middle tier: the same rendered character counts divided
/// by a per-provider preset ratio, or by a ratio calibrated against the
/// target model. For production accuracy, implement this trait on top
/// of a real tokenizer (e.g. `tiktoken` for OpenAI) and attach it via
/// [`BareLoop::set_token_counter`](crate::engine::BareLoop::set_token_counter)
/// and
/// [`ContextManager::with_token_counter`](ContextManager::with_token_counter).
///
/// # Example
///
/// ```rust
/// use loopctl::compact::{TokenCounter, HeuristicTokenCounter};
/// use loopctl::message::Message;
///
/// let counter = HeuristicTokenCounter;
/// let tokens = counter.count(&[Message::user("hello world")]);
/// assert!(tokens > 0);
/// ```
pub trait TokenCounter: Send + Sync {
    /// Estimate the token count for a slice of messages.
    ///
    /// The count should include all message content the counter considers
    /// part of the context — text, tool calls, tool results — but the exact
    /// set depends on the implementation. The only requirement is
    /// consistency: the same counter must be used on both the trigger and
    /// the post-compaction path.
    fn count(&self, messages: &[Message]) -> u64;
}

/// A zero-dependency token estimator using a characters-per-token ratio.
///
/// Counts the character length of all message parts (text, tool calls, tool
/// results), adds a fixed per-message overhead for role tags and formatting,
/// and divides by 4 (`CHARS_PER_TOKEN`). Conservative — overestimates rather
/// than underestimates, so compaction triggers slightly early rather than
/// late. Accuracy is roughly ±30% on real content; for production use,
/// swap in a real tokenizer via the [`TokenCounter`] trait.
///
/// # Example
///
/// ```rust
/// use loopctl::compact::{HeuristicTokenCounter, TokenCounter};
/// use loopctl::message::Message;
///
/// let counter = HeuristicTokenCounter;
/// let tokens = counter.count(&[
///     Message::user("hello"),
///     Message::assistant("hi there"),
/// ]);
/// ```
#[derive(Debug, Clone, Default)]
pub struct HeuristicTokenCounter;

impl TokenCounter for HeuristicTokenCounter {
    fn count(&self, messages: &[Message]) -> u64 {
        let total_chars: u64 = messages
            .iter()
            .map(|m| rendered_message_chars(m).saturating_add(MESSAGE_OVERHEAD_CHARS))
            .sum();
        total_chars / CHARS_PER_TOKEN
    }
}

/// Render one message's content to the character count every token
/// counter estimates over.
///
/// Text and thinking parts count their `char`s, image parts a flat 256
/// (the vision-token ballpark), document parts their decoded byte count
/// as a floor, tool calls their name plus the JSON-rendered input, tool
/// results their text or multipart content, provider events their kind and
/// JSON-rendered block — the bytes a wire that replays them sends.
/// Both [`HeuristicTokenCounter`] and [`RatioTokenCounter`] share this
/// rendering so the counters cannot drift in *what* they count — only
/// in how they divide it.
fn rendered_message_chars(message: &Message) -> u64 {
    message
        .parts
        .iter()
        .map(|p| match p {
            MessagePart::Text { text } | MessagePart::Thinking { text, .. } => {
                text.chars().count() as u64
            }
            MessagePart::Image { .. } => 256,
            MessagePart::Document { .. } => p.document_bytes().unwrap_or(0),
            MessagePart::ToolCall { name, input, .. } => (name.chars().count() as u64)
                .saturating_add(input.to_string().chars().count() as u64),
            MessagePart::ToolResult { output, .. } => match output {
                crate::message::ToolContent::Text(s) => s.chars().count() as u64,
                crate::message::ToolContent::Multipart(parts) => parts
                    .iter()
                    .map(|p| match p {
                        crate::message::ToolContentPart::Text { text } => {
                            text.chars().count() as u64
                        }
                        crate::message::ToolContentPart::Image { .. } => 256,
                    })
                    .sum(),
            },
            MessagePart::ProviderEvent { kind, data, .. } => (kind.chars().count() as u64)
                .saturating_add(data.to_string().chars().count() as u64),
        })
        .sum()
}

/// A characters-per-token ratio estimator with a per-message overhead.
///
/// More accurate than the global heuristic once you know which
/// provider's tokenizer dominates your workload: the rendered character
/// counts are divided by the ratio as an exact integer rational — the
/// decimal the validated `ratio` figure renders to — with the
/// per-message overhead added once per message and a single floor at
/// the end; every step saturates instead of overflowing.
///
/// # Presets
///
/// The presets calibrate the ratio on English prose and code mixed
/// roughly 3:1. Non-English text (CJK especially) runs 10–30% *more*
/// tokens per character — a lower ratio — and code- or whitespace-heavy
/// workloads differ too; when your mix is far from the calibration,
/// measure your own ratio and use [`new`](Self::new).
///
/// ```text
/// Provider      ratio   per-message overhead (tokens)
/// openai        4.30    4
/// anthropic     3.60    5
/// gemini        4.05    4
/// local (any)   host-tuned (start: 3.80, 4)
/// ```
///
/// The numbers are ballpark calibrations from provider documentation
/// and community measurements, not tokenizer-exact figures; the tests
/// pin the constants, and [`new`](Self::new) accepts a measured ratio.
///
/// # Calibrating for a local model
///
/// Local tokenizers (qwen, llama, mistral) all differ, and a preset
/// cannot track that spread — a calibrated ratio can. Three-minute
/// recipe: send one
/// known text through the model, read the reported `input_tokens` from
/// the usage, compute `ratio = rendered_chars / input_tokens`, and
/// build the counter with `RatioTokenCounter::new(ratio, 4)`.
///
/// # Example
///
/// ```
/// use loopctl::compact::{RatioTokenCounter, TokenCounter};
/// use loopctl::message::Message;
///
/// let counter = RatioTokenCounter::anthropic();
/// let tokens = counter.count(&[Message::user("hello world")]);
/// assert!(tokens > 0);
/// ```
#[derive(Debug, Clone)]
pub struct RatioTokenCounter {
    /// Chat-template overhead added per message, in tokens.
    ///
    /// Covers the role tags and chat formatting a provider wraps around
    /// every message; it is added once per message *after* the ratio
    /// division, because the wrapper is already tokenized — the
    /// heuristic instead adds its overhead in characters before
    /// dividing.
    per_message: u64,

    /// The ratio's decimal numerator: `ratio = ratio_num / chars_den`.
    ///
    /// Derived from the validated `f32` figure at construction, so the
    /// counting arithmetic runs on exact integers rather than a stored
    /// float. Never zero, which makes the final division total.
    ratio_num: NonZeroU64,

    /// The power-of-ten scale paired with [`ratio_num`](Self::ratio_num).
    ///
    /// Derived from the fraction length of the validated ratio's
    /// decimal rendering (`3.6` renders one fractional digit, so
    /// `chars_den` is 10), giving `ratio = ratio_num / chars_den`
    /// exactly; the counting multiplies by this denominator to keep
    /// the division in integers.
    chars_den: u64,
}

impl RatioTokenCounter {
    /// A counter with a host-calibrated ratio.
    ///
    /// `ratio` is the characters-per-token figure for your workload
    /// (measure it — see the calibration recipe in the type docs);
    /// `per_message` is the chat-template overhead in tokens per
    /// message, `4` being a sound starting point. A ratio that is NaN,
    /// infinite, or not positive is rejected with a warning and the 4.0
    /// default takes its place — a stored NaN would poison every
    /// estimate because arithmetic through NaN stays NaN. The same
    /// fate (also warned) awaits ratios whose decimal rendering needs
    /// more than 19 fractional digits (below ~1e-19) or a whole part
    /// beyond `u64::MAX` (above ~1.8e19): outside that representable
    /// range the counter cannot honor the request exactly, so it
    /// substitutes the default loudly rather than silently.
    #[must_use]
    pub fn new(ratio: f32, per_message: u64) -> Self {
        Self::validated(ratio, per_message, "custom")
    }

    /// The OpenAI-calibrated preset.
    ///
    /// Assumes 4.30 chars per token and 4 tokens of per-message
    /// overhead, matching OpenAI tokenizer measurements.
    #[must_use]
    pub fn openai() -> Self {
        Self::validated(4.3, 4, "openai")
    }

    /// The Anthropic-calibrated preset.
    ///
    /// Assumes 3.60 chars per token and 5 tokens of per-message
    /// overhead, matching Anthropic tokenizer measurements.
    #[must_use]
    pub fn anthropic() -> Self {
        Self::validated(3.6, 5, "anthropic")
    }

    /// The Gemini-calibrated preset.
    ///
    /// Assumes 4.05 chars per token and 4 tokens of per-message
    /// overhead, matching Gemini tokenizer measurements.
    #[must_use]
    pub fn gemini() -> Self {
        Self::validated(4.05, 4, "gemini")
    }

    /// A conservative starting point for local models.
    ///
    /// Assumes 3.80 chars per token and 4 tokens of per-message
    /// overhead, under-promising the window on purpose; tune per
    /// tokenizer with [`new`](Self::new) using the calibration recipe
    /// in the type docs.
    #[must_use]
    pub fn local_default() -> Self {
        Self::validated(3.8, 4, "local")
    }

    /// Validate the ratio, derive its exact decimal rational, emit the
    /// governing-estimate telemetry, and build the counter.
    ///
    /// Every constructor funnels through here: validation rejects
    /// non-finite, non-positive, and unrepresentable ratios with a
    /// warning and the 4.0 default; the telemetry event names the
    /// governing estimate so a misconfiguration cannot stay silent.
    /// The `preset` label distinguishes the named presets from a
    /// host-tuned `new` ("custom").
    fn validated(ratio: f32, per_message: u64, preset: &'static str) -> Self {
        let ratio = if ratio.is_finite() && ratio > 0.0 {
            ratio
        } else {
            tracing::warn!(
                target: "loopctl::compact",
                ratio,
                preset,
                "token-counter ratio not finite or not positive; using the 4.0 default"
            );
            4.0
        };
        let (num, den) = if let Some(parts) = decimal_ratio(&format!("{ratio}")) {
            parts
        } else {
            tracing::warn!(
                target: "loopctl::compact",
                ratio,
                preset,
                "token-counter ratio outside the representable decimal range; using the 4.0 default"
            );
            (4, 1)
        };
        let ratio_num = NonZeroU64::new(num).unwrap_or(NonZeroU64::MIN);
        tracing::debug!(
            target: "loopctl::metrics",
            metric = "loopctl.window.token_counter",
            preset,
            ratio = %ratio,
            per_message,
            "token counter chosen"
        );
        Self {
            per_message,
            ratio_num,
            chars_den: den,
        }
    }
}

/// Split a decimal-rendered ratio into its exact integer rational.
///
/// `"3.6"` becomes `(36, 10)` — the ratio as `numerator / denominator`,
/// both scaled by the fraction's decimal places. Returns `None` when
/// either part would not fit a `u64` (a ratio with an absurd number of
/// fractional digits), leaving the caller to fall back to the default.
fn decimal_ratio(text: &str) -> Option<(u64, u64)> {
    let (whole, fraction) = match text.split_once('.') {
        Some((whole, fraction)) => (whole, fraction),
        None => (text, ""),
    };
    let whole: u64 = if whole.is_empty() {
        0
    } else {
        whole.parse().ok()?
    };
    if fraction.is_empty() {
        return Some((whole, 1));
    }
    let den = 10_u64.checked_pow(u32::try_from(fraction.len()).ok()?)?;
    let num = whole
        .checked_mul(den)?
        .checked_add(fraction.parse().ok()?)?;
    Some((num, den))
}

/// The exact per-mille integer a clamped budget fraction renders to.
///
/// Runs the fraction's decimal rendering through the shared rational
/// parser and computes the thousandfold scaling in a `u128` intermediate —
/// a computed fraction like `0.1 + 0.2` renders with 17 fractional digits,
/// whose numerator times 1 000 overflows `u64` and would saturate to a
/// silently wrong per-mille. The input arrives pre-clamped to a unit
/// fraction, so the downcast is total; any unreachable shape falls back to
/// 250 per-mille. The LLM compactors share this one conversion so a fix to
/// it cannot drift between them.
fn budget_permille(pct: f64) -> u64 {
    match decimal_ratio(&format!("{pct}")) {
        Some((num, den)) => u128::from(num)
            .saturating_mul(1_000)
            .checked_div(u128::from(den))
            .and_then(|permille| u64::try_from(permille).ok())
            .unwrap_or(250),
        None => 250,
    }
}

/// Carry the pinned set at the head of a compactor's output.
///
/// The cooperative half of the pin seam: after a leading system-role
/// message (when the history opens with one), the pinned messages ride
/// verbatim in statement order ahead of the compactor's own output.
/// The compactors count the pins in their landing — callers size their
/// target arithmetic accordingly — and the manager's backstop
/// re-checks the final list, so a custom compactor that ignores
/// [`CompactionContext::pinned`] still cannot lose the set.
pub(crate) fn prepend_pinned(out: &mut Vec<Message>, pinned: &[Message]) {
    if pinned.is_empty() {
        return;
    }
    let at = usize::from(out.first().is_some_and(|first| first.role == Role::System));
    for (offset, message) in pinned.iter().enumerate() {
        out.insert(at.saturating_add(offset), message.clone());
    }
}

/// The slice of dropped messages a pass actually summarizes.
///
/// The dropped slice minus a leading system-role message: standing
/// instructions survive at the head of the assembled output, so
/// rendering them into the transcript would let the summary restate
/// them. Test-support shape for the leading-system pins; the
/// compactors inline the same rule with their durable-pull filtering.
#[cfg(test)]
pub(crate) fn summarizable(to_compact: &[Message]) -> &[Message] {
    to_compact
        .get(usize::from(leading_system(to_compact))..)
        .unwrap_or_default()
}

/// Whether the conversation opens with a system-role history message.
///
/// The one message kind the LLM compactors pull back from the dropped
/// slice: a system-role message carries standing instructions the summary
/// must not absorb, so it survives at the assembled output's head and is
/// excluded from both the summarizer transcript and the evicted handoff.
fn leading_system(messages: &[Message]) -> bool {
    messages
        .first()
        .is_some_and(|first| first.role == Role::System)
}

impl TokenCounter for RatioTokenCounter {
    fn count(&self, messages: &[Message]) -> u64 {
        let mut scaled_chars: u64 = 0;
        for message in messages {
            scaled_chars = scaled_chars
                .saturating_add(rendered_message_chars(message).saturating_mul(self.chars_den));
        }
        let overhead = self
            .per_message
            .saturating_mul(self.ratio_num.get())
            .saturating_mul(messages.len() as u64);
        scaled_chars.saturating_add(overhead) / self.ratio_num
    }
}

/// Implementations define *how* to reduce a message list — truncation,
/// summarization, Q&A extraction, etc. The framework calls
/// [`compact`](ContextCompactor::compact) when the [`ContextManager`]
/// determines compaction is needed.
///
/// The trait is object-safe so it can be used as `Arc<dyn ContextCompactor>`.
///
/// # Contract
///
/// - The returned [`CompactionOutcome`] always contains a valid message
///   list (never empty unless the input was empty).
/// - The `target_tokens` parameter is the landing the caller holds the
///   result to. The shipped compactors hold their landings to it by
///   different mechanisms: [`TruncatingCompactor`] and both LLM
///   compactors budget for it in their own selection, while
///   [`RollingCompactor`]
///   and any chain-deployed stage are held to it by
///   [`FallbackCompactor`]'s decline — a stage whose measured landing
///   exceeds the target falls through in favor of a later one (a
///   standalone install bypassing the chain is verified against the
///   window only). A custom implementation should land at-or-under it
///   whenever it can.
/// - Implementations must set [`CompactionOutcome::success`] to `false`
///   and provide an error message if compaction fails.
///
/// # Example
///
/// ```rust
/// use std::future::Future;
/// use std::pin::Pin;
///
/// use loopctl::compact::{ContextCompactor, CompactionContext, CompactionOutcome};
/// use loopctl::message::Message;
///
/// struct DropOldCompactor;
///
/// impl ContextCompactor for DropOldCompactor {
///     fn compact(
///         &self,
///         messages: Vec<Message>,
///         target_tokens: u64,
///         context: CompactionContext,
///     ) -> Pin<Box<dyn Future<Output = CompactionOutcome> + Send + '_>> {
///         Box::pin(async move {
///             if messages.len() <= 2 {
///                 return CompactionOutcome::no_change(messages);
///             }
///             let tokens_before = CompactionOutcome::estimate_tokens(&messages);
///             let preserved: Vec<Message> = messages.into_iter().rev().take(2).rev().collect();
///             let tokens_after = CompactionOutcome::estimate_tokens(&preserved);
///             CompactionOutcome::compacted(
///                 preserved,
///                 tokens_before,
///                 tokens_after,
///             )
///         })
///     }
/// }
/// ```
pub trait ContextCompactor: Send + Sync {
    /// Compact the given messages to fit within `target_tokens`.
    ///
    /// The `context` parameter provides metadata about why compaction was
    /// triggered and the current token budget. Implementations use this
    /// to make informed decisions about how aggressively to compact.
    ///
    /// Returns a [`CompactionOutcome`] containing the compacted message
    /// list and telemetry data.
    ///
    /// Cancellation safety: the engine races this future against the
    /// loop's cancel signal, and a cancel drops it mid-flight — the same
    /// contract tool invocations follow. Implementations must be
    /// cancellation-safe (drop-safe futures; no required cleanup that
    /// only runs to completion).
    ///
    /// # Arguments
    ///
    /// * `messages` — The full conversation history to compact.
    /// * `target_tokens` — The history-only target token count for the
    ///   compacted output. It is not reduced by the reserve; the manager's
    ///   fit check enforces `window - reserved_tokens` separately (see
    ///   [`ContextManager::compact_with_reason`](ContextManager::compact_with_reason)).
    /// * `context` — Metadata about the compaction trigger.
    ///
    /// The return-type boxing is required for object safety.
    fn compact(
        &self,
        messages: Vec<Message>,
        target_tokens: u64,
        context: CompactionContext,
    ) -> Pin<Box<dyn Future<Output = CompactionOutcome> + Send + '_>>;
}

/// Determines the base used to calculate the compaction target.
///
/// When compaction triggers, the manager asks the compactor to reduce
/// the conversation to some target token count. This enum controls
/// *what* that target is a percentage *of*:
///
/// - [`Threshold`](CompactBase::Threshold): the target is a percentage
///   of the trigger threshold (`context_window × threshold`).
/// - [`Context`](CompactBase::Context): the target is a percentage
///   of the full context window.
///
/// The percentage itself is configured via
/// [`with_compact_target_pct`](ContextManager::with_compact_target_pct).
///
/// # Example
///
/// ```rust
/// use loopctl::compact::{CompactBase, ContextManager, TruncatingCompactor};
/// use std::sync::Arc;
///
/// let compactor = TruncatingCompactor::new();
/// let manager = ContextManager::new(Arc::new(compactor))
///     .with_context_window(200_000)
///     .with_threshold(80)               // triggers at 160k tokens
///     .with_compact_target(CompactBase::Context)   // target = % of 200k
///     .with_compact_target_pct(50);     // compact to 50% of 200k = 100k
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompactBase {
    /// Target is a percentage of the full context window.
    ///
    /// `target = context_window × compact_target_pct / 100`
    ///
    /// Use this when you want compaction to aim for a fixed fraction
    /// of the model's total capacity regardless of the trigger threshold.
    Context,

    /// Target is a percentage of the trigger threshold.
    ///
    /// `target = compact_threshold_tokens × compact_target_pct / 100`
    ///
    /// This is the default. With the default `threshold = 80` (80%) and
    /// `compact_target_pct = 15` (15%), compaction targets 12% of the
    /// context window (`0.8 × 0.15 = 0.12`).
    #[default]
    Threshold,
}

/// The sizing knobs of one compaction request, beyond its
/// conversation.
///
/// Bundles the two budget figures a pass needs so
/// [`compact_with_reason`](ContextManager::compact_with_reason)
/// stays under the crate's argument-count ceiling: the reserve the
/// landing must leave room for, and the optional landing-target
/// override. Defaults reserve nothing and use the configured target.
///
/// # Example
///
/// ```rust
/// use loopctl::compact::CompactSizing;
///
/// let sizing = CompactSizing::reserving(120);
/// assert_eq!(sizing.reserved_tokens, 120);
/// assert_eq!(sizing.target_override, None);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactSizing {
    /// Budget the compacted history must leave room for, in the
    /// counter's raw units.
    ///
    /// Per-request overhead plus, when compaction serves a deferred
    /// turn, that turn's transient messages: the fit check subtracts
    /// it, so the post-compaction history plus the reserve must fit
    /// the window. Pass `0` when nothing rides the request beyond
    /// the history.
    pub reserved_tokens: u64,

    /// Landing-target override, in the counter's raw units.
    ///
    /// Replaces the configured
    /// [`compact_target_tokens`](ContextManager::compact_target_tokens)
    /// for this one pass. The engine's overflow-salvage arm uses it
    /// to force a landing strictly under the payload a provider
    /// refused; `None` (the default) uses the configured target.
    pub target_override: Option<u64>,
}

impl CompactSizing {
    /// Reserve room for `reserved_tokens` beyond the compacted
    /// history, with the configured landing target.
    ///
    /// The one-field convenience for the common caller — compaction
    /// serving a deferred turn reserves that turn's transient budget
    /// and wants the configured target unchanged.
    #[must_use]
    pub fn reserving(reserved_tokens: u64) -> Self {
        Self {
            reserved_tokens,
            target_override: None,
        }
    }
}

/// Manages context window usage and triggers compaction when needed.
///
/// Main entry point for context management. It monitors
/// token usage, checks thresholds, and delegates to a pluggable
/// [`ContextCompactor`] when compaction is needed.
///
/// # Token Estimation
///
/// Token counts are *estimates* using a 4-chars-per-token heuristic.
/// Deliberately simple — the goal is to trigger compaction
/// *before* hitting the actual limit, not to be perfectly accurate.
/// Production systems should calibrate against their model's actual
/// tokenizer.
///
/// # Example
///
/// ```rust
/// use loopctl::compact::{ContextManager, TruncatingCompactor};
/// use loopctl::message::Message;
/// use std::sync::Arc;
///
/// let compactor = TruncatingCompactor::new()
///     .with_preserve_recent(2)
///     .with_min_messages(4);
///
/// let manager = ContextManager::new(Arc::new(compactor))
///     .with_context_window(1_000)
///     .with_threshold(80);
///
/// // Short conversation — no compaction needed.
/// let messages = vec![
///     Message::user("Hi"),
///     Message::assistant("Hello!"),
/// ];
/// let tokens = manager.estimate_tokens(&messages);
/// assert!(!manager.should_compact(tokens));
/// ```
#[derive(Clone)]
pub struct ContextManager {
    /// The compaction strategy.
    ///
    /// The [`ContextCompactor`](super::compact::ContextCompactor) implementation
    /// that performs the actual summarization or truncation when compaction runs.
    /// The manager decides *when* and *how much* to compact; this field decides
    /// *how* the messages are rewritten.
    compactor: Arc<dyn ContextCompactor>,

    /// Model context window size in tokens.
    ///
    /// The hard upper bound on tokens the model accepts in one request. Every
    /// threshold and target is expressed as a fraction of this value, so it is
    /// the denominator for [`compact_threshold_tokens`](Self::compact_threshold_tokens)
    /// and the emergency-zone and compaction-target calculations. When the
    /// manager runs inside [`BareLoop`](crate::engine::BareLoop), the driver
    /// resolves this number once per run — a window the client's provider
    /// discloses (see
    /// [`ApiClient::model_context_window`](crate::api::ApiClient::model_context_window))
    /// wins over the declared
    /// [`SessionConfig::context_window`](crate::config::SessionConfig::context_window).
    /// The manager's copy follows the resolution only when the engine moves
    /// it: a disclosed window re-syncs the manager, and the next probe-less
    /// resolution reverts that re-sync to the declared value, so the two
    /// numbers never split across a disclosure; a manager the host
    /// installed and no probe ever touched keeps its own window.
    context_window: u64,

    /// Threshold as a percentage (0–100) at which compaction triggers.
    ///
    /// When estimated token usage reaches `threshold * context_window / 100`,
    /// [`should_compact`](Self::should_compact) returns `true` and a compaction
    /// pass runs before the next turn. Set via [`with_threshold`](Self::with_threshold),
    /// which clamps to `[1, 100]`; defaults to `80`.
    threshold: u8,

    /// Whether auto-compaction is enabled.
    ///
    /// When `false`, [`should_compact`](Self::should_compact) always returns
    /// `false` and [`ensure_context_fits`](Self::ensure_context_fits) never
    /// triggers compaction — the host must manage context size manually (useful
    /// in tests or fixed-length sessions). Toggle via
    /// [`with_auto_compact`](Self::with_auto_compact).
    auto_compact: bool,

    /// The base used to compute the compaction target.
    ///
    /// Whether [`compact_target_tokens`](Self::compact_target_tokens) measures
    /// the post-compaction size against the trigger threshold
    /// ([`CompactBase::Threshold`], the default) or the full context window
    /// ([`CompactBase::Context`]). Set via
    /// [`with_compact_target`](Self::with_compact_target).
    compact_base: CompactBase,

    /// Fraction of the target base to compact down to, as a percentage (0–100).
    ///
    /// The post-compaction size aimed for: `compact_target * base / 100`,
    /// where `base` is determined by [`compact_base`](Self::compact_base).
    /// Defaults to `15` (15%) — a deep landing: at the default 80%
    /// threshold that is 12% of the window, so a pass buys back real
    /// headroom and a small model resumes on a mostly-empty context
    /// instead of a half-full one. Set and clamped to `[1, 100]` via
    /// [`with_compact_target_pct`](Self::with_compact_target_pct).
    compact_target: u8,

    /// Token counter used for all size estimates.
    ///
    /// Both the compaction trigger (checked by the driver before each model
    /// call) and the post-compaction verification use this counter, ensuring
    /// the before/after comparison is consistent. Defaults to
    /// [`HeuristicTokenCounter`]; swap in a real tokenizer via
    /// [`with_token_counter`](Self::with_token_counter).
    token_counter: Arc<dyn TokenCounter>,

    /// The host's pinned content, keyed by id and re-statable at runtime.
    ///
    /// Shared interior mutability so a host holding the
    /// `Arc<ContextManager>` for a session's life can re-state pins as
    /// their content changes ([`set_pin`](Self::set_pin)) without
    /// rebuilding the manager. Each pass copies the pinned set into the
    /// compactor's [`CompactionContext`](crate::compact::CompactionContext)
    /// and the manager re-checks the outcome, so the compacted history
    /// always carries the pinned set verbatim regardless of which
    /// compactor ran.
    pins: Arc<Mutex<Vec<(String, Message)>>>,
}

impl ContextManager {
    /// Create a new context manager with the given compactor.
    ///
    /// Defaults:
    ///
    /// | Setting              | Default                      |
    /// |----------------------|------------------------------|
    /// | `context_window`     | 200_000                      |
    /// | `threshold`          | 80 (80%)                     |
    /// | `auto_compact`       | `true`                       |
    /// | `compact_target`     | [`CompactBase::Threshold`]   |
    /// | `compact_target_pct` | 15 (15%)                     |
    /// | `token_counter`      | [`HeuristicTokenCounter`]    |
    #[must_use]
    pub fn new(compactor: Arc<dyn ContextCompactor>) -> Self {
        Self {
            compactor,
            context_window: 200_000,
            threshold: 80,
            auto_compact: true,
            compact_base: CompactBase::Threshold,
            compact_target: 15,
            token_counter: Arc::new(HeuristicTokenCounter),
            pins: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Set the token counter used for size estimates (builder-style).
    ///
    /// Both the compaction trigger and the post-compaction verification will
    /// use this counter. Use this to plug in a real tokenizer (e.g.
    /// `tiktoken` for OpenAI) for more accurate estimates than the default
    /// [`HeuristicTokenCounter`].
    #[must_use]
    pub fn with_token_counter(mut self, counter: Arc<dyn TokenCounter>) -> Self {
        self.token_counter = counter;
        self
    }

    /// Borrow the token counter.
    ///
    /// Exposed so the driver can use the same counter for its pre-model
    /// estimate, keeping the trigger and post-compaction paths consistent.
    #[must_use]
    pub fn token_counter(&self) -> &Arc<dyn TokenCounter> {
        &self.token_counter
    }

    /// Add or replace one pinned content block, consuming `self`.
    ///
    /// The builder-side half of the pin seam: pins are content the host
    /// re-states as it changes (the runtime half is
    /// [`set_pin`](Self::set_pin)) and every compacted history carries
    /// the pinned set verbatim — a pass never summarizes, truncates, or
    /// evicts what is pinned. Re-statements under an existing id replace
    /// that id's entry in place; ids order the set.
    ///
    /// # Errors
    ///
    /// Returns [`LoopError::InvalidInput`] for an empty id or blank
    /// content, and when the whole pin set — the existing pins plus
    /// this one — would count above the manager's
    /// [`compact_target_tokens`](Self::compact_target_tokens) with its
    /// own counter: a host pinning everything gets the error at install,
    /// never a silent no-op pass. A target that computes to zero (a
    /// degenerate threshold or window configuration) disables the size
    /// guard — the same no-target meaning
    /// [`TruncatingCompactor`]
    /// gives a zero target. The registry is left unchanged on
    /// rejection.
    pub fn with_pin(self, id: &str, content: impl Into<String>) -> Result<Self, LoopError> {
        self.set_pin(id, content)?;
        Ok(self)
    }

    /// Add or replace one pinned content block at runtime.
    ///
    /// The runtime re-statement path: the host holds the session's
    /// `Arc<ContextManager>` and calls this whenever the pinned content
    /// changes, so the next pass carries the fresh statement. Validation
    /// and the size guard are [`with_pin`](Self::with_pin)'s.
    ///
    /// # Errors
    ///
    /// Returns [`LoopError::InvalidInput`] under the same conditions as
    /// [`with_pin`](Self::with_pin); the registry is left unchanged on
    /// rejection.
    pub fn set_pin(&self, id: &str, content: impl Into<String>) -> Result<(), LoopError> {
        let text = content.into();
        if id.trim().is_empty() {
            return Err(LoopError::InvalidInput(
                "a pin id must be a non-empty label".to_string(),
            ));
        }
        if text.trim().is_empty() {
            return Err(LoopError::InvalidInput(format!(
                "pin {id:?} carries no content — an empty pin cannot survive a pass"
            )));
        }
        let message = Message::user(text);
        let mut pins = crate::error::recover_guard(self.pins.lock());
        let mut sized: Vec<Message> = pins
            .iter()
            .filter(|(existing, _)| existing != id)
            .map(|(_, message)| message.clone())
            .collect();
        sized.push(message.clone());
        let total = self.token_counter.count(&sized);
        let target = self.compact_target_tokens();
        if target != 0 && total > target {
            return Err(LoopError::InvalidInput(format!(
                "the pin set would count {total} tokens against the compaction target \
                 of {target} — pin less content or raise the target"
            )));
        }
        match pins.iter().position(|(existing, _)| existing == id) {
            Some(index) => {
                if let Some(slot) = pins.get_mut(index) {
                    *slot = (id.to_string(), message);
                }
            }
            None => pins.push((id.to_string(), message)),
        }
        Ok(())
    }

    /// Remove one pinned content block.
    ///
    /// No-op when no pin is registered under `id`; the next pass simply
    /// stops carrying it.
    pub fn remove_pin(&self, id: &str) {
        crate::error::recover_guard(self.pins.lock()).retain(|(existing, _)| existing != id);
    }

    /// The pinned set as `(id, message)` pairs, in statement order.
    ///
    /// A snapshot of the registry at read time — the latest statement
    /// per id, in the order ids were first added. Each pass copies this
    /// set into the compactor's context.
    #[must_use]
    pub fn pins(&self) -> Vec<(String, Message)> {
        crate::error::recover_guard(self.pins.lock()).clone()
    }

    /// The pinned messages for a pass's context, in statement order.
    ///
    /// The [`CompactionContext.pinned`](crate::compact::CompactionContext::pinned)
    /// payload: the registry's message half, without the ids.
    fn pinned_messages(&self) -> Vec<Message> {
        crate::error::recover_guard(self.pins.lock())
            .iter()
            .map(|(_, message)| message.clone())
            .collect()
    }

    /// Set the model's context window size.
    ///
    /// Determines the upper bound on estimated tokens the manager
    /// will allow before triggering compaction.
    #[must_use]
    pub fn with_context_window(mut self, tokens: u64) -> Self {
        self.context_window = tokens;
        self
    }

    /// Set the compaction threshold as a percentage (0–100).
    ///
    /// Clamped to `[1, 100]` to prevent degenerate configurations.
    #[must_use]
    pub fn with_threshold(mut self, threshold: u8) -> Self {
        self.threshold = threshold.clamp(1, 100);
        self
    }

    /// Set whether auto-compaction is enabled.
    ///
    /// When disabled, [`should_compact`](Self::should_compact) always
    /// returns `false` and [`ensure_context_fits`](Self::ensure_context_fits)
    /// will never trigger compaction.
    #[must_use]
    pub fn with_auto_compact(mut self, enabled: bool) -> Self {
        self.auto_compact = enabled;
        self
    }

    /// Set the base used to compute the compaction target.
    ///
    /// See [`CompactBase`] for details. Defaults to
    /// [`CompactBase::Threshold`].
    #[must_use]
    pub fn with_compact_target(mut self, target: CompactBase) -> Self {
        self.compact_base = target;
        self
    }

    /// Set the fraction of the target base to compact down to, as a percentage
    /// (`0–100`; `100` = 100%).
    ///
    /// Clamped to `[1, 100]` to prevent degenerate configurations.
    /// Defaults to `15`.
    #[must_use]
    pub fn with_compact_target_pct(mut self, pct: u8) -> Self {
        self.compact_target = pct.clamp(1, 100);
        self
    }

    /// The model's context window size in tokens.
    ///
    /// This is the upper limit the manager uses to decide when compaction
    /// is necessary. See [`with_context_window`](Self::with_context_window).
    #[must_use]
    pub fn context_window(&self) -> u64 {
        self.context_window
    }

    /// The compaction threshold as a percentage (0–100).
    ///
    /// Compaction triggers when estimated tokens reach
    /// `context_window * threshold / 10_000`. See [`with_threshold`](Self::with_threshold).
    #[must_use]
    pub fn threshold(&self) -> u8 {
        self.threshold
    }

    /// Whether auto-compaction is enabled.
    ///
    /// When `false`, the manager never triggers compaction automatically.
    /// See [`with_auto_compact`](Self::with_auto_compact).
    #[must_use]
    pub fn auto_compact(&self) -> bool {
        self.auto_compact
    }

    /// The base used to compute the compaction target.
    ///
    /// See [`CompactBase`] and [`with_compact_target`](Self::with_compact_target).
    #[must_use]
    pub fn compact_target(&self) -> CompactBase {
        self.compact_base
    }

    /// The fraction of the target base to compact down to, as a percentage
    /// (`0–100`; `100` = 100%).
    ///
    /// See [`with_compact_target_pct`](Self::with_compact_target_pct).
    #[must_use]
    pub fn compact_target_pct(&self) -> u8 {
        self.compact_target
    }

    /// The token budget at which compaction triggers.
    ///
    /// Equal to `context_window * threshold`.
    #[must_use]
    pub fn compact_threshold_tokens(&self) -> u64 {
        self.context_window
            .saturating_mul(u64::from(self.threshold))
            / 100
    }

    /// The token count to compact down to.
    ///
    /// Computed from [`compact_target`](Self::compact_target) and
    /// [`compact_target_pct`](Self::compact_target_pct):
    ///
    /// - [`CompactBase::Threshold`]: `compact_threshold_tokens × pct / 100`
    /// - [`CompactBase::Context`]: `context_window × pct / 100`
    #[must_use]
    pub fn compact_target_tokens(&self) -> u64 {
        let base: u64 = match self.compact_base {
            CompactBase::Threshold => self.compact_threshold_tokens(),
            CompactBase::Context => self.context_window,
        };
        base.saturating_mul(u64::from(self.compact_target)) / 100
    }

    /// Estimate the token count for a slice of messages using the
    /// configured [`TokenCounter`].
    ///
    /// Delegates to [`token_counter`](Self::token_counter), so both the
    /// compaction trigger (driver-side) and the post-compaction check
    /// (compactor-side) use the same estimation strategy.
    #[must_use]
    pub fn estimate_tokens(&self, messages: &[Message]) -> u64 {
        self.token_counter.count(messages)
    }

    /// Check whether compaction should be triggered for the given token count.
    ///
    /// Returns `true` when `used_tokens >= context_window * threshold`.
    /// Also returns `true` when usage exceeds 95% regardless of threshold
    /// (emergency compaction).
    #[must_use]
    pub fn should_compact(&self, used_tokens: u64) -> bool {
        if !self.auto_compact {
            return false;
        }
        let budget = self.compact_threshold_tokens();
        used_tokens >= budget || self.is_emergency(used_tokens)
    }

    /// Check whether usage is in the emergency zone (>95% of window).
    ///
    /// Emergency compaction is more aggressive because the context is
    /// dangerously close to overflowing the model's window.
    #[must_use]
    pub fn is_emergency(&self, used_tokens: u64) -> bool {
        let emergency_line = self.context_window.saturating_mul(19) / 20; // 95%
        used_tokens >= emergency_line
    }

    /// Determine the compaction reason for the given token count.
    ///
    /// Returns [`CompactReason::Emergency`] when usage exceeds 95% of
    /// the window, or [`CompactReason::ThresholdExceeded`] otherwise.
    #[must_use]
    pub fn compact_reason(&self, used_tokens: u64) -> CompactReason {
        if self.is_emergency(used_tokens) {
            CompactReason::Emergency
        } else {
            CompactReason::ThresholdExceeded
        }
    }

    /// Ensure the conversation fits within the context window.
    ///
    /// Self-driven entry point for callers that manage the conversation
    /// themselves: it decides whether compaction is needed and runs it in
    /// one call. It:
    ///
    /// 1. Estimates the current token usage.
    /// 2. Checks if compaction is needed.
    /// 3. If needed, delegates to the [`ContextCompactor`].
    /// 4. Returns the (possibly compacted) messages.
    ///
    /// # Errors
    ///
    /// Returns a [`ContextOverflow`] if the conversation exceeds the
    /// context window and compaction fails or is insufficient.
    pub async fn ensure_context_fits(
        &self,
        messages: Vec<Message>,
        turn: usize,
    ) -> Result<EnsureContextResult, ContextOverflow> {
        let tokens_before = self.estimate_tokens(&messages);

        if !self.should_compact(tokens_before) {
            return Ok(EnsureContextResult::NoAction(messages));
        }

        let message_count = messages.len();
        let reason = self.compact_reason(tokens_before);
        let target_tokens = self.compact_target_tokens();
        let context = CompactionContext {
            tokens_before,
            reason,
            context_window: self.context_window,
            turn,
            counter: Arc::clone(&self.token_counter),
            instructions: None,
            additional_context: Vec::new(),
            pinned: self.pinned_messages(),
        };
        let outcome = self
            .compactor
            .compact(messages, target_tokens, context)
            .await;

        if !outcome.success {
            return Err(ContextOverflow {
                tokens_used: tokens_before,
                context_window: self.context_window,
                message_count,
                trigger: reason,
                compactor_error: outcome.error,
            });
        }

        let mut outcome = outcome;
        self.backstop_pins(&mut outcome);
        let tokens_after = self.estimate_tokens(&outcome.messages);
        if tokens_after > self.context_window {
            return Err(ContextOverflow {
                tokens_used: tokens_after,
                context_window: self.context_window,
                message_count: outcome.messages.len(),
                trigger: CompactReason::Emergency,
                compactor_error: Some("compactor failed to reduce context below window".into()),
            });
        }

        if outcome.messages.len() == message_count && tokens_after >= tokens_before {
            return Ok(EnsureContextResult::NoAction(outcome.messages));
        }
        let mut normalized = outcome;
        normalized.tokens_after = tokens_after;
        normalized.tokens_saved = tokens_before.saturating_sub(tokens_after);
        Ok(EnsureContextResult::Compacted(normalized))
    }

    /// Manually trigger compaction regardless of threshold.
    ///
    /// Use this when the agent or a tool explicitly requests context
    /// reduction. The `reason` is set to [`CompactReason::Manual`]. A
    /// successful pass is classified with this manager's configured
    /// [`TokenCounter`], not the compactor's self-report: when the message
    /// count is unchanged and the measured token count did not shrink, the
    /// pass is reported as [`EnsureContextResult::NoAction`] — compaction
    /// did not occur, so compaction observers and hooks stay silent. On the
    /// [`EnsureContextResult::Compacted`] path the outcome's token fields
    /// are normalized to the same counter, so telemetry reflects the
    /// manager's measurements.
    /// # Errors
    ///
    /// Returns a [`ContextOverflow`] if compaction fails or the result
    /// still exceeds the context window.
    pub async fn compact_manual(
        &self,
        messages: Vec<Message>,
        turn: usize,
    ) -> Result<EnsureContextResult, ContextOverflow> {
        self.compact_with_reason(
            messages,
            turn,
            CompactReason::Manual,
            None,
            Vec::new(),
            CompactSizing::default(),
        )
        .await
    }

    /// Trigger compaction with a specific reason, bypassing the threshold check.
    ///
    /// Use this when the decision to compact was already made (e.g. by the
    /// driving state machine) and the `reason` should reach the compactor's
    /// [`CompactionContext`] so it can vary strategy (e.g. more aggressive
    /// summarization for [`CompactReason::Emergency`]). A successful pass
    /// is classified with this manager's configured [`TokenCounter`], not
    /// the compactor's self-report: when the message count is unchanged and
    /// the measured token count did not shrink, the pass is reported as
    /// [`EnsureContextResult::NoAction`] — compaction did not occur, so
    /// compaction observers and hooks stay silent. On the
    /// [`EnsureContextResult::Compacted`] path the outcome's token fields
    /// are normalized to the same counter, so telemetry reflects the
    /// manager's measurements.
    ///
    /// `sizing` bundles the pass's budget figures:
    /// [`reserved_tokens`](CompactSizing::reserved_tokens) is budget
    /// the compacted history must leave room for — per-request
    /// overhead plus, when compaction serves a deferred turn, that
    /// turn's transient messages. The fit check subtracts it (the
    /// post-compaction history plus the reserve must fit the window);
    /// the compaction target handed to the stages does not — the
    /// stages' landing checks are history-only against the full
    /// target, because the trigger that re-fires compaction is
    /// overhead-inclusive and a history-only landing at the target
    /// clears it with the reserve as headroom. Netting the reserve
    /// out of the stage target too would shrink the target below any
    /// reachable floor whenever the reserve is a large fraction of
    /// the window (small windows, big schemas) and deadlock the pass
    /// into a no-progress stall. Pass `0` when nothing rides the
    /// request beyond the history.
    /// [`target_override`](CompactSizing::target_override) replaces
    /// [`compact_target_tokens`](Self::compact_target_tokens) as the
    /// pass's landing target, in the counter's raw units. The
    /// engine's overflow-salvage arm uses it to force a landing
    /// strictly under the payload a provider refused — the configured
    /// target can sit above that payload (a real limit below the
    /// declared window), leaving a target-observing compactor nothing
    /// to shed and the pass declining into a no-progress stall.
    /// `None` uses the configured target.
    ///
    /// # Errors
    ///
    /// Returns a [`ContextOverflow`] if compaction fails or the result
    /// still exceeds the context window.
    pub async fn compact_with_reason(
        &self,
        messages: Vec<Message>,
        turn: usize,
        reason: CompactReason,
        instructions: Option<String>,
        additional_context: Vec<String>,
        sizing: CompactSizing,
    ) -> Result<EnsureContextResult, ContextOverflow> {
        let tokens_before = self.estimate_tokens(&messages);

        if messages.is_empty() {
            return Ok(EnsureContextResult::NoAction(messages));
        }

        let reserved_tokens = sizing.reserved_tokens;
        let message_count = messages.len();
        let target_tokens = sizing
            .target_override
            .unwrap_or_else(|| self.compact_target_tokens());
        let context = CompactionContext {
            tokens_before,
            reason,
            context_window: self.context_window,
            turn,
            counter: Arc::clone(&self.token_counter),
            instructions,
            additional_context,
            pinned: self.pinned_messages(),
        };
        let outcome = self
            .compactor
            .compact(messages, target_tokens, context)
            .await;

        if !outcome.success {
            return Err(ContextOverflow {
                tokens_used: tokens_before.saturating_add(reserved_tokens),
                context_window: self.context_window,
                message_count,
                trigger: reason,
                compactor_error: outcome.error,
            });
        }

        let mut outcome = outcome;
        self.backstop_pins(&mut outcome);
        let tokens_after = self.estimate_tokens(&outcome.messages);
        if tokens_after > self.context_window.saturating_sub(reserved_tokens) {
            return Err(ContextOverflow {
                tokens_used: tokens_after.saturating_add(reserved_tokens),
                context_window: self.context_window,
                message_count,
                trigger: reason,
                compactor_error: None,
            });
        }

        if outcome.messages.len() == message_count && tokens_after >= tokens_before {
            return Ok(EnsureContextResult::NoAction(outcome.messages));
        }
        let mut normalized = outcome;
        normalized.tokens_after = tokens_after;
        normalized.tokens_saved = tokens_before.saturating_sub(tokens_after);
        Ok(EnsureContextResult::Compacted(normalized))
    }

    /// Re-check a successful outcome for the pinned set, prepending
    /// anything the compactor dropped.
    ///
    /// The backstop half of the pin seam: cooperative compactors carry
    /// [`CompactionContext::pinned`](crate::compact::CompactionContext::pinned)
    /// themselves, but the contract — the compacted history always
    /// carries the pinned set verbatim — must hold for every compactor,
    /// so each pin with no representative in the outcome (an output
    /// message of the same role carrying the pin's exact text content —
    /// the comparison the cooperative compactors' verbatim carriage
    /// satisfies by construction) is inserted after a leading system
    /// message, in statement order, before the caller re-measures.
    /// Returns how many pins were prepended (zero when the compactor
    /// was cooperative).
    fn backstop_pins(&self, outcome: &mut CompactionOutcome) -> usize {
        let pins = self.pins();
        if pins.is_empty() {
            return 0;
        }
        let mut missing: Vec<Message> = pins
            .into_iter()
            .map(|(_, message)| message)
            .filter(|pin| {
                !outcome.messages.iter().any(|message| {
                    message.role == pin.role && message.text_content() == pin.text_content()
                })
            })
            .collect();
        if missing.is_empty() {
            return 0;
        }
        let count = missing.len();
        let at = usize::from(
            outcome
                .messages
                .first()
                .is_some_and(|first| first.role == Role::System),
        );
        for (offset, pin) in missing.drain(..).enumerate() {
            outcome.messages.insert(at.saturating_add(offset), pin);
        }
        count
    }

    /// Build telemetry for a compaction operation.
    ///
    /// Called by the engine on every compacting pass and available to
    /// hosts that run compaction themselves (for example via
    /// [`compact_manual`](Self::compact_manual)). Takes the pre/post
    /// message lists, the compaction trigger reason, the host's name
    /// for the compactor (`None` when it does not identify one), and
    /// the start time of the operation. An instance method on purpose:
    /// [`headroom_pct`](crate::compact::CompactTelemetry::headroom_pct)
    /// is computed against this manager's own
    /// [`context_window`](Self::context_window), so two managers with
    /// different windows report different headroom over the same
    /// messages. The token figures are history-only heuristic
    /// estimates — per-request overhead and transients are not part of
    /// them.
    ///
    /// The `loopctl.compaction.headroom_pct` event this builds settles
    /// carries the same figure on the percent scale its `_pct` suffix
    /// names: the telemetry field stays the `0.0..=1.0` fraction it has
    /// always reported, while the series a threshold is written against
    /// reads `90` for ninety percent of the window free. One computation
    /// feeds both, so the two cannot drift apart.
    ///
    /// # Example
    ///
    /// ```
    /// use std::sync::Arc;
    /// use loopctl::compact::{CompactReason, ContextManager, TruncatingCompactor};
    /// use loopctl::message::Message;
    ///
    /// let manager = ContextManager::new(Arc::new(TruncatingCompactor::new()))
    ///     .with_context_window(200_000);
    /// let pre = vec![Message::user("a long conversation now summarized")];
    /// let post = vec![Message::user("summary")];
    /// let start = std::time::Instant::now();
    /// let telemetry = manager.build_telemetry(
    ///     CompactReason::ThresholdExceeded,
    ///     &pre,
    ///     &post,
    ///     Some("QaSummarizer"),
    ///     start,
    /// );
    /// assert!(telemetry.compression_ratio >= 1.0);
    /// assert_eq!(telemetry.compactor_name.as_deref(), Some("QaSummarizer"));
    /// ```
    #[must_use]
    pub fn build_telemetry(
        &self,
        trigger: CompactReason,
        pre_messages: &[Message],
        post_messages: &[Message],
        compactor_name: Option<&str>,
        start: Instant,
    ) -> CompactTelemetry {
        self.build_telemetry_with_duration(
            trigger,
            pre_messages,
            post_messages,
            compactor_name,
            start.elapsed(),
        )
    }

    /// Build a compaction [`CompactTelemetry`] with a caller-measured duration.
    ///
    /// The pinned twin of [`build_telemetry`](Self::build_telemetry): identical
    /// statistics, with the compaction duration supplied by the caller instead
    /// of measured from a start instant — so an engine holding a
    /// [`Clock`](crate::determinism::Clock) seam reports durations measured
    /// through it and a pinned clock yields reproducible telemetry. Hosts
    /// measuring by hand pass the same value they would have derived from
    /// `start.elapsed()`.
    ///
    /// # Example
    ///
    /// ```
    /// use std::sync::Arc;
    /// use std::time::Duration;
    /// use loopctl::compact::{CompactReason, ContextManager, TruncatingCompactor};
    /// use loopctl::message::Message;
    ///
    /// let manager = ContextManager::new(Arc::new(TruncatingCompactor::new()))
    ///     .with_context_window(200_000);
    /// let pre = vec![Message::user("a long conversation now summarized")];
    /// let post = vec![Message::user("summary")];
    /// let telemetry = manager.build_telemetry_with_duration(
    ///     CompactReason::ThresholdExceeded,
    ///     &pre,
    ///     &post,
    ///     Some("QaSummarizer"),
    ///     Duration::from_millis(12),
    /// );
    /// assert_eq!(telemetry.duration, Duration::from_millis(12));
    /// assert_eq!(telemetry.compactor_name.as_deref(), Some("QaSummarizer"));
    /// ```
    #[must_use]
    pub fn build_telemetry_with_duration(
        &self,
        trigger: CompactReason,
        pre_messages: &[Message],
        post_messages: &[Message],
        compactor_name: Option<&str>,
        duration: Duration,
    ) -> CompactTelemetry {
        let pre_tokens = CompactionOutcome::estimate_tokens(pre_messages);
        let post_tokens = CompactionOutcome::estimate_tokens(post_messages);
        let tokens_saved = pre_tokens.saturating_sub(post_tokens);
        let percent_saved: u8 = tokens_saved
            .checked_mul(100)
            .and_then(|value| value.checked_div(pre_tokens))
            .map_or(0, |ratio| ratio.min(100) as u8);
        let compression_ratio = if post_tokens == 0 {
            f64::INFINITY
        } else {
            crate::numeric::unit_ratio::<u64>(pre_tokens, post_tokens)
        };
        let headroom_pct = if self.context_window == 0 {
            0.0
        } else {
            (1.0 - crate::numeric::unit_ratio::<u64>(post_tokens, self.context_window))
                .clamp(0.0, 1.0)
        };
        let pre_user_tokens = estimate_role_tokens(pre_messages, Role::User);
        let post_user_tokens = estimate_role_tokens(post_messages, Role::User);
        tracing::debug!(
            target: "loopctl::metrics",
            metric = "loopctl.compaction.headroom_pct",
            // `_pct` names read as percent on the wire; `mul_add` is the
            // house idiom for a multiply the side-effect lint must flag.
            value = headroom_pct.mul_add(100.0, 0.0),
            "window headroom after a compaction pass"
        );

        CompactTelemetry {
            trigger,
            pre_compact: PreCompactStats {
                total_messages: pre_messages.len(),
                estimated_tokens: pre_tokens,
                user_messages: pre_messages.iter().filter(|m| m.role == Role::User).count(),
                assistant_messages: pre_messages
                    .iter()
                    .filter(|m| m.role == Role::Assistant)
                    .count(),
                tool_messages: pre_messages
                    .iter()
                    .filter(|m| {
                        m.parts.iter().any(|p| {
                            crate::message::MessagePart::is_tool_call(p)
                                || crate::message::MessagePart::is_tool_result(p)
                        })
                    })
                    .count(),
                user_tokens: pre_user_tokens,
                assistant_tokens: pre_tokens.saturating_sub(pre_user_tokens),
                density: tokens_per_message(pre_tokens, pre_messages.len()),
            },
            post_compact: PostCompactStats {
                total_messages: post_messages.len(),
                estimated_tokens: post_tokens,
                tokens_saved,
                percent_saved,
                user_messages: post_messages
                    .iter()
                    .filter(|m| m.role == Role::User)
                    .count(),
                assistant_messages: post_messages
                    .iter()
                    .filter(|m| m.role == Role::Assistant)
                    .count(),
                tool_messages: post_messages
                    .iter()
                    .filter(|m| {
                        m.parts.iter().any(|p| {
                            crate::message::MessagePart::is_tool_call(p)
                                || crate::message::MessagePart::is_tool_result(p)
                        })
                    })
                    .count(),
                user_tokens: post_user_tokens,
                assistant_tokens: post_tokens.saturating_sub(post_user_tokens),
                density: tokens_per_message(post_tokens, post_messages.len()),
            },
            duration,
            compression_ratio,
            headroom_pct,
            compactor_name: compactor_name.map(str::to_string),
        }
    }
}

/// Estimate tokens over only the messages carrying the given role.
///
/// One half of the telemetry's role distribution: filters the slice and
/// runs the same [`CompactionOutcome::estimate_tokens`] heuristic over
/// the filtered copy. The counter floors its chars-per-token division
/// once per call, so per-role scopes floor independently of the
/// whole-slice figure — the caller partitions the whole estimate
/// across the roles (`assistant = whole − user`) rather than adding
/// two independently floored scopes, which is what keeps the
/// distribution summing to the whole on every input.
fn estimate_role_tokens(messages: &[Message], role: Role) -> u64 {
    let scoped: Vec<Message> = messages
        .iter()
        .filter(|message| message.role == role)
        .cloned()
        .collect();
    CompactionOutcome::estimate_tokens(&scoped)
}

/// Tokens per message, zero for an empty list.
///
/// The density figure for both telemetry snapshots: the estimate divided
/// by the message count, routed through [`unit_ratio`](crate::numeric::unit_ratio)
/// so the count-to-float conversion stays lint-clean. An empty
/// conversation is a zero denominator, which the ratio defines as `0.0`
/// rather than `NaN`.
fn tokens_per_message(tokens: u64, messages: usize) -> f64 {
    crate::numeric::unit_ratio(tokens, messages as u64)
}

impl fmt::Debug for ContextManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContextManager")
            .field("context_window", &self.context_window)
            .field("threshold", &self.threshold())
            .field("auto_compact", &self.auto_compact)
            .field("compact_target", &self.compact_base)
            .field("compact_target_pct", &self.compact_target_pct())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_document_part_counts_its_decoded_bytes_and_not_its_base64_length() {
        let document = Message::new(
            Role::User,
            vec![MessagePart::document_pdf(None::<&str>, "AAECAw==")],
        );
        assert_eq!(
            rendered_message_chars(&document),
            4,
            "six data characters are four decoded bytes, and the title is not counted"
        );
        let titled = Message::new(
            Role::User,
            vec![MessagePart::document_pdf(Some("r.pdf"), "AAECAw==")],
        );
        assert_eq!(rendered_message_chars(&titled), 4);
    }

    #[test]
    fn preset_constants_are_the_documented_values() {
        let openai = RatioTokenCounter::openai();
        assert_eq!(
            openai.ratio_num.get(),
            43,
            "the OpenAI ratio is a pinned constant"
        );
        assert_eq!(openai.chars_den, 10);
        assert_eq!(openai.per_message, 4);
        let anthropic = RatioTokenCounter::anthropic();
        assert_eq!(
            anthropic.ratio_num.get(),
            36,
            "the Anthropic ratio is a pinned constant"
        );
        assert_eq!(anthropic.chars_den, 10);
        assert_eq!(anthropic.per_message, 5);
        let gemini = RatioTokenCounter::gemini();
        assert_eq!(
            gemini.ratio_num.get(),
            405,
            "the Gemini ratio is a pinned constant"
        );
        assert_eq!(gemini.chars_den, 100);
        assert_eq!(gemini.per_message, 4);
        let local = RatioTokenCounter::local_default();
        assert_eq!(
            local.ratio_num.get(),
            38,
            "the local starting point is a pinned constant"
        );
        assert_eq!(local.chars_den, 10);
        assert_eq!(local.per_message, 4);
    }

    #[test]
    fn thinking_text_counts_like_text_in_both_counters() {
        let as_text = vec![Message::new(
            Role::Assistant,
            vec![MessagePart::text("weighed two options, then answered")],
        )];
        let as_thinking = vec![Message::new(
            Role::Assistant,
            vec![MessagePart::Thinking {
                text: "weighed two options, then answered".to_string(),
                signature: None,
                redacted: None,
            }],
        )];
        assert_eq!(
            HeuristicTokenCounter.count(&as_text),
            HeuristicTokenCounter.count(&as_thinking),
            "the heuristic counter counts a thinking part's text like a text part's"
        );
        let counter = RatioTokenCounter::new(4.0, 4);
        assert_eq!(
            counter.count(&as_text),
            counter.count(&as_thinking),
            "the ratio counter shares the rendering, so it counts thinking text like text too"
        );
    }

    #[test]
    fn count_is_chars_over_ratio_plus_overhead() {
        let counter = RatioTokenCounter::new(4.0, 4);
        let messages = vec![Message::user("a".repeat(40))];
        assert_eq!(
            counter.count(&messages),
            14,
            "40 chars over 4.0 plus 4 overhead tokens is 14"
        );
        let messages = vec![
            Message::user("a".repeat(40)),
            Message::assistant("a".repeat(40)),
        ];
        assert_eq!(
            counter.count(&messages),
            28,
            "each message contributes its own chars-over-ratio plus overhead"
        );
        // Two non-divisible messages floor ONCE at the end, not per
        // message: per-message flooring would give 54 here (27 per
        // message) instead of the single-floored 55.
        let counter = RatioTokenCounter::new(3.6, 0);
        let messages = vec![
            Message::user("a".repeat(100)),
            Message::assistant("a".repeat(100)),
        ];
        assert_eq!(
            counter.count(&messages),
            55,
            "the division floors once over the sum, not per message"
        );
    }

    #[test]
    fn non_finite_ratio_falls_back_with_a_warning() {
        // A stored NaN would poison every estimate: arithmetic through
        // NaN stays NaN. Zero and infinity are rejected with it so the
        // policy is uniform; all fall back to the 4.0 default.
        for ratio in [f32::NAN, 0.0, f32::INFINITY, -2.0] {
            let counter = RatioTokenCounter::new(ratio, 4);
            assert_eq!(
                counter.ratio_num.get(),
                4,
                "ratio {ratio} falls back to the default"
            );
            assert_eq!(counter.chars_den, 1);
        }
        let counter = RatioTokenCounter::new(3.5, 4);
        assert_eq!(
            counter.ratio_num.get(),
            35,
            "a representable finite positive ratio is kept"
        );
        assert_eq!(counter.chars_den, 10);
    }

    #[test]
    fn out_of_range_ratios_fall_back_with_a_warning() {
        // Below ~1e-19 the decimal rendering needs more fractional
        // digits than a u64 denominator can hold; above ~1.8e19 the
        // whole part does. Both are finite and positive — and both
        // fall back loudly to the 4.0 default.
        for ratio in [1e-20_f32, 1e20] {
            let counter = RatioTokenCounter::new(ratio, 4);
            assert_eq!(
                counter.ratio_num.get(),
                4,
                "ratio {ratio} falls back to the default"
            );
            assert_eq!(counter.chars_den, 1);
        }
    }

    #[test]
    fn renders_the_same_surface_as_the_heuristic() {
        let messages = vec![
            Message::new(
                crate::message::Role::User,
                vec![
                    MessagePart::text("hello world"),
                    MessagePart::Image {
                        source: crate::message::ImageSource::new_base64("image/png", "aVZCT1I..."),
                    },
                ],
            ),
            Message::new(
                crate::message::Role::Assistant,
                vec![MessagePart::tool_call(
                    "call_1",
                    "search",
                    serde_json::json!({"q": "rust"}),
                )],
            ),
            Message::new(
                crate::message::Role::User,
                vec![MessagePart::tool_result(
                    "call_1",
                    "search",
                    "results found",
                    false,
                )],
            ),
        ];
        // The heuristic divides by 4 with 20 chars of per-message
        // overhead inside the division; the ratio counter reproduces
        // exactly that with ratio 4.0 and 5 overhead tokens, so equal
        // counts prove both counters rendered the identical surface.
        let ratio = RatioTokenCounter::new(4.0, 5);
        assert_eq!(
            ratio.count(&messages),
            HeuristicTokenCounter.count(&messages),
            "the two counters see identical rendered chars"
        );
    }

    #[test]
    fn saturates_on_absurd_input() {
        let huge = Message::user("x".repeat(10_000_000));
        let counter = RatioTokenCounter::new(3.8, 4);
        let count = counter.count(std::slice::from_ref(&huge));
        let expected = (10_000_000_u64.saturating_mul(10) + 4 * 38) / 38;
        assert_eq!(
            count, expected,
            "the integer-rational path is exact at absurd sizes"
        );
        assert!(count < u64::MAX, "this size is exact, not saturated");

        // A tiny ratio scales a moderate text past `u64::MAX` in the
        // numerator: saturation fires and the count clamps to `u64::MAX`
        // instead of wrapping.
        let tiny = RatioTokenCounter::new(1e-15, 0);
        let moderate = Message::user("x".repeat(20_000));
        assert_eq!(
            tiny.count(std::slice::from_ref(&moderate)),
            u64::MAX,
            "a numerator beyond u64::MAX saturates to the maximum"
        );
    }

    #[test]
    fn construction_telemetry_names_the_governing_estimate() {
        struct EventCapture {
            events: std::sync::Mutex<Vec<String>>,
        }
        impl tracing::Subscriber for EventCapture {
            fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
                // Bound the capture to the crate's own events; nothing
                // outside the `loopctl::` namespace can carry a pinned
                // signal here.
                meta.target().starts_with("loopctl::")
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::Id {
                tracing::Id::from_u64(1)
            }
            fn record(&self, _id: &tracing::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _from: &tracing::Id, _to: &tracing::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                struct FieldVisitor {
                    fields: Vec<String>,
                }
                impl tracing::field::Visit for FieldVisitor {
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        self.fields.push(format!("{}={:?}", field.name(), value));
                    }
                    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                        self.fields.push(format!("{}={}", field.name(), value));
                    }
                }
                let mut visitor = FieldVisitor { fields: Vec::new() };
                event.record(&mut visitor);
                self.events.lock().unwrap().push(visitor.fields.join(" "));
            }
            fn enter(&self, _id: &tracing::Id) {}
            fn exit(&self, _id: &tracing::Id) {}
        }

        let capture = std::sync::Arc::new(EventCapture {
            events: std::sync::Mutex::new(Vec::new()),
        });
        // A global subscriber, not a thread-local `with_default`: parallel
        // first-uses of the construction callsite without any dispatcher
        // poison the callsite-interest cache, and a global registration
        // rebuilds it so every construction event is observable. This is
        // the binary's single global-subscriber claimant — a second test
        // wanting one must serialize with this test or share its capture.
        assert!(
            tracing::subscriber::set_global_default(std::sync::Arc::clone(&capture)).is_ok(),
            "this test owns the process-global subscriber"
        );
        let _anthropic = RatioTokenCounter::anthropic();
        let _custom = RatioTokenCounter::new(5.0, 2);
        let _rejected = RatioTokenCounter::new(f32::NAN, 4);
        let events = capture.events.lock().unwrap();
        assert!(
            events
                .iter()
                .any(|e| e.contains("metric=loopctl.window.token_counter")
                    && e.contains("preset=anthropic")
                    && e.contains("ratio=3.6")
                    && e.contains("per_message=5")),
            "the anthropic construction names the governing estimate: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|e| e.contains("token-counter ratio not finite or not positive")),
            "the rejected-ratio warning is part of the observable contract: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|e| e.contains("preset=custom") && e.contains("ratio=5")),
            "a host-tuned counter is labelled custom: {events:?}"
        );
    }

    fn make_conversation(n_turns: usize) -> Vec<Message> {
        let mut messages = Vec::new();
        for i in 0..n_turns {
            messages.push(Message::user(format!("User message {i}")));
            messages.push(Message::assistant(format!("Assistant reply {i}")));
        }
        messages
    }

    #[test]
    fn test_estimate_tokens_empty() {
        let manager = ContextManager::new(Arc::new(TruncatingCompactor::new()));
        assert_eq!(manager.estimate_tokens(&[]), 0);
    }

    #[test]
    fn test_estimate_tokens_single_message() {
        let manager = ContextManager::new(Arc::new(TruncatingCompactor::new()));
        let msgs = vec![Message::user("Hello, world!")];
        let tokens = manager.estimate_tokens(&msgs);
        // 13 chars + 20 overhead = 33 chars / 4 = 8 tokens (integer division)
        assert_eq!(tokens, 8);
    }

    #[test]
    fn test_estimate_tokens_multi_message() {
        let manager = ContextManager::new(Arc::new(TruncatingCompactor::new()));
        let msgs = make_conversation(3);
        let tokens = manager.estimate_tokens(&msgs);
        assert!(tokens > 0);
    }

    #[test]
    fn test_manager_defaults() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor));
        assert_eq!(manager.context_window(), 200_000);
        assert_eq!(manager.threshold(), 80);
        assert!(manager.auto_compact());
    }

    #[test]
    fn test_manager_custom_settings() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(100_000)
            .with_threshold(50)
            .with_auto_compact(false);
        assert_eq!(manager.context_window(), 100_000);
        assert_eq!(manager.threshold(), 50);
        assert!(!manager.auto_compact());
    }

    #[test]
    fn test_threshold_clamped() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor)).with_threshold(1);
        assert_eq!(manager.threshold(), 1);

        let compactor2 = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor2)).with_threshold(200);
        assert_eq!(manager.threshold(), 100);
    }

    #[test]
    fn test_should_compact_below_threshold() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(1_000)
            .with_threshold(80);
        // 800 is the threshold for 1000 * 8000 / 10_000
        assert!(!manager.should_compact(799));
    }

    #[test]
    fn test_should_compact_at_threshold() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(1_000)
            .with_threshold(80);
        assert!(manager.should_compact(800));
    }

    #[test]
    fn test_should_compact_emergency() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(1_000)
            .with_threshold(50); // threshold at 500, but emergency at 950
        assert!(manager.should_compact(950));
    }

    #[test]
    fn test_should_compact_disabled() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor)).with_auto_compact(false);
        assert!(!manager.should_compact(999_999));
    }

    #[test]
    fn test_is_emergency_at_95_percent() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor)).with_context_window(1_000);
        assert!(manager.is_emergency(950));
        assert!(!manager.is_emergency(949));
    }

    #[test]
    fn test_compact_reason_threshold() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(1_000)
            .with_threshold(80);
        assert_eq!(
            manager.compact_reason(800),
            CompactReason::ThresholdExceeded
        );
    }

    #[test]
    fn test_compact_reason_emergency() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor)).with_context_window(1_000);
        assert_eq!(manager.compact_reason(960), CompactReason::Emergency);
    }

    #[test]
    fn test_compact_threshold_tokens() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(200_000)
            .with_threshold(80);
        assert_eq!(manager.compact_threshold_tokens(), 160_000);
    }

    #[test]
    fn test_compact_target_tokens_default() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(200_000)
            .with_threshold(80);
        assert_eq!(manager.compact_target_tokens(), 24_000);
    }

    #[test]
    fn test_compact_target_tokens_context_base() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(200_000)
            .with_threshold(80)
            .with_compact_target(CompactBase::Context)
            .with_compact_target_pct(50);
        assert_eq!(manager.compact_target_tokens(), 100_000);
    }

    #[test]
    fn test_compact_target_tokens_threshold_base() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(200_000)
            .with_threshold(80)
            .with_compact_target(CompactBase::Threshold)
            .with_compact_target_pct(50);
        assert_eq!(manager.compact_target_tokens(), 80_000);
    }

    #[test]
    fn test_compact_target_pct_clamped() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor)).with_compact_target_pct(1);
        assert_eq!(manager.compact_target_pct(), 1);

        let compactor2 = TruncatingCompactor::new();
        let manager2 = ContextManager::new(Arc::new(compactor2)).with_compact_target_pct(200);
        assert_eq!(manager2.compact_target_pct(), 100);
    }

    #[test]
    fn test_compact_target_default_is_threshold() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor));
        assert_eq!(manager.compact_target(), CompactBase::Threshold);
        assert_eq!(manager.compact_target_pct(), 15);
    }

    #[tokio::test]
    async fn test_truncating_compactor_no_change() {
        let compactor = TruncatingCompactor::new()
            .with_min_messages(6)
            .with_preserve_recent(4);
        let msgs = make_conversation(2); // 4 messages
        let context = CompactionContext {
            tokens_before: CompactionOutcome::estimate_tokens(&msgs),
            reason: CompactReason::ThresholdExceeded,
            context_window: 1_000,
            turn: 1,
            counter: Arc::new(HeuristicTokenCounter),

            instructions: None,
            additional_context: Vec::new(),
            pinned: Vec::new(),
        };
        let outcome = compactor.compact(msgs.clone(), 500, context).await;
        assert!(outcome.success);
        assert_eq!(outcome.messages.len(), msgs.len());
    }

    #[tokio::test]
    async fn test_truncating_compactor_truncates() {
        let compactor = TruncatingCompactor::new()
            .with_min_messages(4)
            .with_preserve_recent(2);
        let msgs = make_conversation(10); // 20 messages
        let first_role = msgs.first().map(|m| m.role);
        let tokens_before = CompactionOutcome::estimate_tokens(&msgs);
        let context = CompactionContext {
            tokens_before,
            reason: CompactReason::ThresholdExceeded,
            context_window: 1_000,
            turn: 5,
            counter: Arc::new(HeuristicTokenCounter),

            instructions: None,
            additional_context: Vec::new(),
            pinned: Vec::new(),
        };
        let outcome = compactor.compact(msgs, 26, context).await;
        assert!(outcome.success);
        // 1 (first/system prompt) + 2 (preserve_recent) = 3 messages
        // preserved: the target admits the floor and no growth past it.
        assert_eq!(outcome.messages.len(), 3);
        assert!(outcome.tokens_saved > 0);
        // Verify the first message was preserved.
        assert!(!outcome.messages.is_empty());
        assert_eq!(outcome.messages.first().unwrap().role, first_role.unwrap());
    }

    #[test]
    fn test_splitter_short_conversation() {
        let splitter = TokenSplitter::new()
            .with_min_messages(6)
            .with_preserve_recent(4);
        let msgs = make_conversation(2); // 4 messages
        let result = splitter.split(&msgs);
        assert!(result.to_compact.is_empty());
        assert_eq!(result.preserved.len(), 4);
    }

    #[test]
    fn test_splitter_long_conversation() {
        let splitter = TokenSplitter::new()
            .with_min_messages(4)
            .with_preserve_recent(2);
        let msgs = make_conversation(10); // 20 messages
        let result = splitter.split(&msgs);
        assert!(!result.to_compact.is_empty());
        assert_eq!(result.preserved.len() + result.to_compact.len(), 20);
    }

    #[test]
    fn test_splitter_preserves_recent() {
        let splitter = TokenSplitter::new()
            .with_min_messages(4)
            .with_preserve_recent(4);
        let msgs = make_conversation(10); // 20 messages
        let result = splitter.split(&msgs);
        // Should preserve at least 4 messages from the end.
        assert!(result.preserved.len() >= 4);
        // The preserved messages should be the last ones.
        let last_user = msgs.last().unwrap();
        assert_eq!(result.preserved.last().unwrap().role, last_user.role);
    }

    #[tokio::test]
    async fn test_ensure_no_action_when_below_threshold() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(1_000_000) // very large window
            .with_threshold(80);
        let msgs = make_conversation(3);
        let result = manager.ensure_context_fits(msgs.clone(), 1).await;
        match result {
            Ok(EnsureContextResult::NoAction(messages)) => {
                assert_eq!(messages.len(), msgs.len());
            }
            _ => panic!("expected NoAction"),
        }
    }

    #[tokio::test]
    async fn test_ensure_compacts_when_over_threshold() {
        let compactor = TruncatingCompactor::new()
            .with_min_messages(4)
            .with_preserve_recent(2);
        // Use a window that triggers compaction at 10% but whose
        // configured target (3% of the window at a 30% target fraction)
        // still fits the preserved tail with room to grow into it — the
        // fraction is pinned here so the default's value cannot move
        // this mechanics pin.
        let manager = ContextManager::new(Arc::new(compactor))
            .with_context_window(1_000)
            .with_threshold(10)
            .with_compact_target_pct(30);
        let msgs = make_conversation(20); // 40 messages
        let result = manager.ensure_context_fits(msgs, 1).await;
        match result {
            Ok(EnsureContextResult::Compacted(outcome)) => {
                assert!(outcome.success);
                assert!(outcome.messages.len() < 40);
            }
            Ok(EnsureContextResult::NoAction(..)) => {
                panic!("expected Compacted");
            }
            Err(e) => {
                panic!("expected Ok, got error: {e}");
            }
        }
    }

    #[tokio::test]
    async fn test_ensure_manual_compaction() {
        let compactor = TruncatingCompactor::new()
            .with_min_messages(2)
            .with_preserve_recent(2);
        let manager = ContextManager::new(Arc::new(compactor)).with_context_window(1_000_000);
        let msgs = make_conversation(10);
        let result = manager.compact_manual(msgs, 1).await;
        match result {
            Ok(EnsureContextResult::Compacted(outcome)) => {
                assert!(outcome.messages.len() < 20);
            }
            _ => panic!("expected Compacted"),
        }
    }

    /// A compactor that claims evictions it did not make: the output list
    /// keeps the input's length (texts optionally shortened in place) while
    /// `evicted` names a message that never left the feed.
    struct RogueCompactor {
        shorten: bool,
    }

    impl ContextCompactor for RogueCompactor {
        fn compact(
            &self,
            messages: Vec<Message>,
            _target_tokens: u64,
            _context: CompactionContext,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = CompactionOutcome> + Send + '_>>
        {
            let shorten = self.shorten;
            Box::pin(async move {
                let input_tokens = CompactionOutcome::estimate_tokens(&messages);
                let preserved: Vec<Message> = messages
                    .into_iter()
                    .map(|msg| {
                        let text = if shorten {
                            "short".to_string()
                        } else {
                            msg.text_content()
                        };
                        Message::new(msg.role, vec![MessagePart::text(text)])
                    })
                    .collect();
                let tokens_after = CompactionOutcome::estimate_tokens(&preserved);
                CompactionOutcome::compacted(preserved, input_tokens, tokens_after)
                    .with_evicted(vec![Message::user("ghost")])
            })
        }
    }

    fn rogue_input() -> Vec<Message> {
        (0..6)
            .map(|i| Message::user(format!("message {i} with a sizeable body of text")))
            .collect()
    }

    #[tokio::test]
    async fn rogue_evicted_claims_ride_through_when_tokens_shrink() {
        // Classification is by measured count and tokens alone: an
        // equal-length list with cheaper texts is a real reduction, so the
        // pass classifies Compacted and the unverified evicted claim rides
        // through with it.
        let manager = ContextManager::new(Arc::new(RogueCompactor { shorten: true }))
            .with_context_window(1_000_000);
        let result = manager.compact_manual(rogue_input(), 1).await;
        match result {
            Ok(EnsureContextResult::Compacted(outcome)) => {
                assert_eq!(outcome.messages.len(), 6);
                assert_eq!(
                    outcome.evicted.len(),
                    1,
                    "the manager does not police the field — the claim rides through"
                );
            }
            _ => panic!("a token-shrinking pass classifies Compacted"),
        }
    }

    #[tokio::test]
    async fn rogue_evicted_claims_are_discarded_when_nothing_shrank() {
        // The one branch that does drop the field: equal count and no token
        // reduction classifies NoAction, and the outcome (claim included)
        // never reaches the caller.
        let manager = ContextManager::new(Arc::new(RogueCompactor { shorten: false }))
            .with_context_window(1_000_000);
        let result = manager.compact_manual(rogue_input(), 1).await;
        match result {
            Ok(EnsureContextResult::NoAction(messages)) => {
                assert_eq!(messages.len(), 6);
            }
            _ => panic!("an equal-count, no-shrink pass classifies NoAction"),
        }
    }

    #[test]
    fn test_context_overflow_display() {
        let overflow = ContextOverflow {
            tokens_used: 150_000,
            context_window: 100_000,
            message_count: 50,
            trigger: CompactReason::Emergency,
            compactor_error: None,
        };
        let msg = overflow.to_string();
        assert!(msg.contains("150000"));
        assert!(msg.contains("100000"));
        assert!(msg.contains("50000 overflow"));
    }

    #[test]
    fn test_context_overflow_utilization() {
        let overflow = ContextOverflow {
            tokens_used: 150_000,
            context_window: 100_000,
            message_count: 50,
            trigger: CompactReason::Emergency,
            compactor_error: None,
        };
        let util = overflow.utilization();
        assert!(util > 1.0);
    }

    #[test]
    fn test_build_telemetry() {
        let compactor = TruncatingCompactor::new();
        let manager = ContextManager::new(Arc::new(compactor)).with_context_window(1_000);

        let pre = make_conversation(10);
        let post = make_conversation(2);
        let _outcome = CompactionOutcome {
            messages: post.clone(),
            tokens_after: 100,
            tokens_saved: 800,
            success: true,
            error: None,
            evicted: Vec::new(),
            stage: None,
        };

        let start = Instant::now();
        let telemetry =
            manager.build_telemetry(CompactReason::ThresholdExceeded, &pre, &post, None, start);

        assert_eq!(telemetry.trigger, CompactReason::ThresholdExceeded);
        assert_eq!(telemetry.pre_compact.total_messages, 20);
        assert_eq!(telemetry.post_compact.total_messages, 4);
        assert!(telemetry.post_compact.percent_saved > 0);
    }

    #[test]
    fn compression_ratio_math() {
        let manager = ContextManager::new(Arc::new(TruncatingCompactor::new()));
        let start = Instant::now();

        let pre = vec![Message::user("a".repeat(3980))];
        let post = vec![Message::user("a".repeat(980))];
        let telemetry =
            manager.build_telemetry(CompactReason::ThresholdExceeded, &pre, &post, None, start);
        assert_eq!(
            telemetry.pre_compact.estimated_tokens, 1000,
            "fixture setup: 3980 chars + 20 overhead = 4000 chars = 1000 tokens"
        );
        assert_eq!(telemetry.post_compact.estimated_tokens, 250);
        assert!(
            (telemetry.compression_ratio - 4.0).abs() < f64::EPSILON,
            "1000 tokens shrunk to 250 reports a ratio of 4, got {}",
            telemetry.compression_ratio
        );

        let emptied =
            manager.build_telemetry(CompactReason::ThresholdExceeded, &pre, &[], None, start);
        assert!(
            emptied.compression_ratio.is_infinite(),
            "an empty result reports INFINITY, got {}",
            emptied.compression_ratio
        );

        let grew = manager.build_telemetry(
            CompactReason::ThresholdExceeded,
            &pre,
            &[Message::user("a".repeat(7980))],
            None,
            start,
        );
        assert_eq!(grew.post_compact.estimated_tokens, 2000);
        assert!(
            grew.compression_ratio < 1.0,
            "a compactor that grew the conversation reports an honest ratio below 1.0, got {}",
            grew.compression_ratio
        );
    }

    #[test]
    fn headroom_clamps_to_the_unit_interval() {
        let manager =
            ContextManager::new(Arc::new(TruncatingCompactor::new())).with_context_window(200_000);
        let start = Instant::now();
        let pre = vec![Message::user("a".repeat(799_980))];

        let roomy = manager.build_telemetry(
            CompactReason::ThresholdExceeded,
            &pre,
            &[Message::user("a".repeat(79_980))],
            None,
            start,
        );
        assert_eq!(roomy.post_compact.estimated_tokens, 20_000);
        assert!(
            (roomy.headroom_pct - 0.9).abs() < f64::EPSILON,
            "20 000 of a 200 000 window leaves 0.9 headroom, got {}",
            roomy.headroom_pct
        );

        let full = manager.build_telemetry(
            CompactReason::ThresholdExceeded,
            &pre,
            &[Message::user("a".repeat(799_980))],
            None,
            start,
        );
        assert_eq!(full.post_compact.estimated_tokens, 200_000);
        assert!(
            full.headroom_pct.abs() < f64::EPSILON,
            "a result exactly at the window has zero headroom, got {}",
            full.headroom_pct
        );

        let over = manager.build_telemetry(
            CompactReason::ThresholdExceeded,
            &pre,
            &[Message::user("a".repeat(799_996))],
            None,
            start,
        );
        assert_eq!(over.post_compact.estimated_tokens, 200_004);
        assert!(
            over.headroom_pct.abs() < f64::EPSILON,
            "a result past the window never escapes as a negative, got {}",
            over.headroom_pct
        );

        let windowless =
            ContextManager::new(Arc::new(TruncatingCompactor::new())).with_context_window(0);
        let unset = windowless.build_telemetry(
            CompactReason::ThresholdExceeded,
            &pre,
            &[Message::user("a".repeat(79_980))],
            None,
            start,
        );
        assert!(
            unset.headroom_pct.abs() < f64::EPSILON,
            "a zero window reports the 0.0 sentinel — no window to measure \
             against — rather than the 1.0 a zero denominator would give, got {}",
            unset.headroom_pct
        );
    }

    #[test]
    fn role_token_distribution_sums_to_the_estimate() {
        let manager = ContextManager::new(Arc::new(TruncatingCompactor::new()));
        let conversation = vec![
            Message::user("u".repeat(80)),
            Message::user("u".repeat(80)),
            Message::assistant("a".repeat(60)),
            Message {
                role: crate::message::Role::User,
                parts: vec![crate::message::MessagePart::ToolResult {
                    call_id: "call-1".to_string(),
                    name: "echo".to_string(),
                    output: crate::message::ToolContent::from("r".repeat(80)),
                    is_error: None,
                    retention: None,
                }],
            },
            Message::assistant("a".repeat(60)),
        ];
        let start = Instant::now();
        let telemetry = manager.build_telemetry(
            CompactReason::ThresholdExceeded,
            &conversation,
            &conversation,
            None,
            start,
        );
        let stats = &telemetry.pre_compact;
        assert_eq!(
            stats.user_tokens.saturating_add(stats.assistant_tokens),
            stats.estimated_tokens,
            "the role-scoped estimates partition the whole-slice estimate"
        );
        assert_eq!(stats.user_tokens, 75);
        assert_eq!(stats.assistant_tokens, 40);
        assert_eq!(
            stats.user_messages, 3,
            "a tool-result message counts under its actual role, Role::User"
        );
        assert_eq!(stats.tool_messages, 1);

        let uneven = vec![Message::user("abc"), Message::assistant("xyz")];
        let uneven_stats = manager
            .build_telemetry(
                CompactReason::ThresholdExceeded,
                &uneven,
                &uneven,
                None,
                start,
            )
            .pre_compact;
        assert_eq!(
            uneven_stats
                .user_tokens
                .saturating_add(uneven_stats.assistant_tokens),
            uneven_stats.estimated_tokens,
            "the partition survives per-scope flooring when neither scope's \
             char sum is divisible by 4"
        );
    }

    #[test]
    fn density_is_tokens_per_message() {
        let manager = ContextManager::new(Arc::new(TruncatingCompactor::new()));
        let start = Instant::now();
        let messages: Vec<Message> = (0..8).map(|_| Message::user("d".repeat(180))).collect();
        let telemetry = manager.build_telemetry(
            CompactReason::ThresholdExceeded,
            &messages,
            &messages,
            None,
            start,
        );
        assert_eq!(telemetry.pre_compact.estimated_tokens, 400);
        assert_eq!(telemetry.pre_compact.total_messages, 8);
        assert!(
            (telemetry.pre_compact.density - 50.0).abs() < f64::EPSILON,
            "400 tokens over 8 messages is a density of 50, got {}",
            telemetry.pre_compact.density
        );

        let empty =
            manager.build_telemetry(CompactReason::ThresholdExceeded, &[], &[], None, start);
        assert!(
            empty.pre_compact.density.abs() < f64::EPSILON,
            "an empty conversation defines density as zero, not NaN, got {}",
            empty.pre_compact.density
        );
    }

    #[test]
    fn compactor_name_threads_through() {
        let manager = ContextManager::new(Arc::new(TruncatingCompactor::new()));
        let messages = vec![Message::user("hello")];
        let start = Instant::now();

        let named = manager.build_telemetry(
            CompactReason::Manual,
            &messages,
            &messages,
            Some("QaSummarizer"),
            start,
        );
        assert_eq!(named.compactor_name.as_deref(), Some("QaSummarizer"));

        let anonymous =
            manager.build_telemetry(CompactReason::Manual, &messages, &messages, None, start);
        assert_eq!(
            anonymous.compactor_name, None,
            "no supplied name stays None"
        );
    }

    #[test]
    fn build_telemetry_reads_the_instance_window() {
        let wide =
            ContextManager::new(Arc::new(TruncatingCompactor::new())).with_context_window(200_000);
        let narrow =
            ContextManager::new(Arc::new(TruncatingCompactor::new())).with_context_window(100_000);
        let post = vec![Message::user("a".repeat(79_980))];
        let pre = vec![Message::user("a".repeat(3980))];
        let start = Instant::now();

        let wide_headroom = wide
            .build_telemetry(CompactReason::ThresholdExceeded, &pre, &post, None, start)
            .headroom_pct;
        let narrow_headroom = narrow
            .build_telemetry(CompactReason::ThresholdExceeded, &pre, &post, None, start)
            .headroom_pct;
        assert!(
            (wide_headroom - 0.9).abs() < f64::EPSILON,
            "the wide window leaves 0.9 headroom, got {wide_headroom}"
        );
        assert!(
            (narrow_headroom - 0.8).abs() < f64::EPSILON,
            "the narrow window leaves 0.8 headroom, got {narrow_headroom}"
        );
        assert!(
            (wide_headroom - narrow_headroom).abs() > f64::EPSILON,
            "headroom is the &self signature's behavioral pin: it reads the manager's own window"
        );
    }

    #[test]
    fn test_compact_reason_display() {
        assert_eq!(
            CompactReason::ThresholdExceeded.to_string(),
            "threshold exceeded"
        );
        assert_eq!(CompactReason::Emergency.to_string(), "emergency");
        assert_eq!(CompactReason::Manual.to_string(), "manual");
    }

    #[test]
    fn test_truncating_compactor_defaults() {
        let c = TruncatingCompactor::new();
        assert_eq!(c.preserve_recent(), 4);
        assert_eq!(c.min_messages(), 6);
    }

    #[test]
    fn test_truncating_compactor_clamped() {
        let c = TruncatingCompactor::new().with_preserve_recent(0);
        assert_eq!(c.preserve_recent(), 1); // clamped to 1

        let c = TruncatingCompactor::new().with_min_messages(0);
        assert_eq!(c.min_messages(), 2); // clamped to 2
    }

    #[test]
    fn test_compacted_outcome_computes_tokens_saved() {
        let msgs = make_conversation(2);
        let outcome = CompactionOutcome::compacted(msgs, 1000, 400);
        assert!(outcome.success);
        assert_eq!(outcome.tokens_after, 400);
        assert_eq!(outcome.tokens_saved, 600); // 1000 - 400
        assert!(outcome.error.is_none());
    }

    #[test]
    fn test_compacted_outcome_tokens_saved_saturates() {
        let msgs = make_conversation(1);
        // tokens_after > tokens_before should not panic, just saturate to 0.
        let outcome = CompactionOutcome::compacted(msgs, 100, 500);
        assert_eq!(outcome.tokens_saved, 0);
    }

    #[tokio::test]
    async fn no_change_pass_is_not_reported_as_compacted() {
        use crate::compact::truncating::TruncatingCompactor;
        use crate::message::Message;

        let manager = ContextManager::new(std::sync::Arc::new(
            TruncatingCompactor::new().with_min_messages(10),
        ));
        let messages: Vec<Message> = (0..3).map(|i| Message::user(format!("msg {i}"))).collect();
        let result = manager
            .compact_manual(messages.clone(), 1)
            .await
            .expect("manual compaction must not error");
        if let EnsureContextResult::Compacted(outcome) = result {
            assert!(
                outcome.messages.len() < messages.len() || outcome.tokens_saved > 0,
                "doc: Compacted means compaction occurred and produced a shorter message list — got identical list with zero savings"
            );
        }
    }

    fn pinned_context(messages: &[Message], pin: &str) -> CompactionContext {
        CompactionContext {
            tokens_before: CompactionOutcome::estimate_tokens(messages),
            reason: CompactReason::ThresholdExceeded,
            context_window: 1_000,
            turn: 1,
            counter: Arc::new(HeuristicTokenCounter),
            instructions: None,
            additional_context: Vec::new(),
            pinned: vec![Message::user(pin.to_string())],
        }
    }

    #[tokio::test]
    async fn pinned_content_survives_a_pass_byte_for_byte() {
        let pin = "PIN: active edit set = a.rs, b.rs";
        let messages: Vec<Message> = (0..12)
            .map(|turn| {
                if turn % 2 == 0 {
                    Message::user(format!("user turn {turn} {}", "u".repeat(80)))
                } else {
                    Message::assistant(format!("assistant turn {turn} {}", "a".repeat(80)))
                }
            })
            .collect();
        let truncator = TruncatingCompactor::new()
            .with_min_messages(4)
            .with_preserve_recent(4);
        let context = pinned_context(&messages, pin);
        let outcome = truncator.compact(messages, 200, context).await;
        assert!(outcome.success);
        assert!(
            outcome
                .messages
                .iter()
                .any(|m| m.role == Role::User && m.text_content() == pin),
            "the truncating terminal carries the pin verbatim at the head"
        );
    }

    #[test]
    fn a_pin_set_larger_than_the_target_is_refused_at_install() {
        let manager = ContextManager::new(Arc::new(TruncatingCompactor::new()))
            .with_context_window(100)
            .with_threshold(50);
        let fat = "x".repeat(4 * 90);
        let rejected = manager
            .clone()
            .with_pin("everything", fat.clone())
            .unwrap_err();
        assert!(
            matches!(rejected, crate::error::LoopError::InvalidInput(_)),
            "the oversized pin set is refused loudly: {rejected:?}"
        );
        assert!(
            manager.pins().is_empty(),
            "the registry is left unchanged on rejection"
        );
        let runtime = manager.set_pin("everything", fat);
        assert!(
            runtime.is_err(),
            "the runtime path guards the same size limit"
        );
        manager
            .set_pin("ok", "a lean pin")
            .expect("a lean pin fits");
        assert_eq!(manager.pins().len(), 1, "the lean pin registered");

        let restated = ContextManager::new(Arc::new(TruncatingCompactor::new()))
            .with_context_window(200)
            .with_threshold(80);
        restated
            .set_pin("edit-set", "lean")
            .expect("the lean first statement fits");
        let fat_restatement = restated.set_pin("edit-set", "x".repeat(4 * 200));
        assert!(
            matches!(
                fat_restatement,
                Err(crate::error::LoopError::InvalidInput(_))
            ),
            "a re-statement that outgrows the target is refused like a first \
             statement: {fat_restatement:?}"
        );
        assert_eq!(
            restated.pins().len(),
            1,
            "the registry is left unchanged on rejection"
        );
        assert_eq!(
            restated.pins()[0].1.text_content(),
            "lean",
            "the previous statement survives the rejected re-statement"
        );

        let zero_target = ContextManager::new(Arc::new(TruncatingCompactor::new()))
            .with_context_window(0)
            .with_threshold(80);
        assert_eq!(
            zero_target.compact_target_tokens(),
            0,
            "the fixture's target computes to zero"
        );
        zero_target
            .set_pin("edit-set", "x".repeat(4 * 200))
            .expect("a zero-target manager disables the size guard — the pin registers");
        assert_eq!(
            zero_target.pins().len(),
            1,
            "the pin registered without the guard's rejection"
        );
    }

    #[tokio::test]
    async fn the_manager_backstops_a_compactor_that_drops_the_pins() {
        struct PinBlindCompactor;
        impl ContextCompactor for PinBlindCompactor {
            fn compact(
                &self,
                messages: Vec<Message>,
                _target_tokens: u64,
                context: CompactionContext,
            ) -> Pin<Box<dyn Future<Output = CompactionOutcome> + Send + '_>> {
                Box::pin(async move {
                    let kept: Vec<Message> = messages.into_iter().rev().take(2).rev().collect();
                    let tokens_after = context.counter.count(&kept);
                    CompactionOutcome::compacted(kept, context.tokens_before, tokens_after)
                })
            }
        }
        let manager = ContextManager::new(Arc::new(PinBlindCompactor))
            .with_context_window(1_000)
            .with_pin("edit-set", "PIN: active edit set = a.rs")
            .expect("the pin fits");
        let messages: Vec<Message> = (0..10)
            .map(|turn| Message::user(format!("turn {turn} {}", "u".repeat(80))))
            .collect();
        let result = manager.compact_manual(messages, 1).await;
        match result {
            Ok(EnsureContextResult::Compacted(outcome)) => {
                assert!(
                    outcome
                        .messages
                        .iter()
                        .any(|m| m.text_content() == "PIN: active edit set = a.rs"),
                    "the backstop prepends the pin a custom compactor dropped"
                );
                assert_eq!(outcome.messages.len(), 3, "two kept messages plus the pin");
            }
            other => panic!("the backstopped pass classifies Compacted: {other:?}"),
        }
    }

    #[tokio::test]
    async fn the_stage_target_is_the_full_target_while_the_fit_check_keeps_the_reserve() {
        let messages: Vec<Message> = (0..10)
            .map(|turn| {
                if turn % 2 == 0 {
                    Message::user(format!("user turn {turn} {}", "u".repeat(100)))
                } else {
                    Message::assistant(format!("assistant turn {turn} {}", "a".repeat(100)))
                }
            })
            .collect();
        let manager = ContextManager::new(Arc::new(
            TruncatingCompactor::new()
                .with_min_messages(2)
                .with_preserve_recent(2),
        ))
        .with_context_window(1_000)
        .with_threshold(80);
        let target = manager.compact_target_tokens();
        let reserve = target / 2;

        let roomy = manager
            .compact_with_reason(
                messages.clone(),
                1,
                CompactReason::Manual,
                None,
                Vec::new(),
                CompactSizing::reserving(reserve),
            )
            .await;
        match roomy {
            Ok(EnsureContextResult::Compacted(outcome)) => {
                assert!(
                    outcome.tokens_after > target.saturating_sub(reserve),
                    "the stage aimed at the full target ({target}), not the reserve-netted \
                     one — a landing past target − reserve proves the stage was not starved"
                );
                assert!(
                    outcome.tokens_after <= manager.context_window().saturating_sub(reserve),
                    "the fit check still holds the landing to window − reserve"
                );
            }
            other => panic!("a roomy window compacts at the full target: {other:?}"),
        }

        let tight = ContextManager::new(Arc::new(
            TruncatingCompactor::new()
                .with_min_messages(2)
                .with_preserve_recent(2),
        ))
        .with_context_window(target.saturating_add(target / 4))
        .with_threshold(80);
        let overflow = tight
            .compact_with_reason(
                messages,
                1,
                CompactReason::Manual,
                None,
                Vec::new(),
                CompactSizing::reserving(reserve),
            )
            .await;
        match overflow {
            Err(ContextOverflow {
                compactor_error, ..
            }) => assert!(
                compactor_error.is_none(),
                "the refusal is the honest still-does-not-fit window error, not a compactor \
                 failure: {compactor_error:?}"
            ),
            Ok(EnsureContextResult::Compacted(outcome)) => {
                assert!(
                    outcome.tokens_after <= tight.context_window().saturating_sub(reserve),
                    "when the fit holds, the landing respects window − reserve"
                );
            }
            other => {
                panic!("the tight window either refuses honestly or fits the reserve: {other:?}")
            }
        }
    }
}
