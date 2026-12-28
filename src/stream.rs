//! Streaming event types for LLM API responses.
//!
//! Types used when consuming Server-Sent Events
//! (SSE) based streaming responses from LLM APIs. The core [`StreamEvent`]
//! enum represents each discrete event in the stream lifecycle, while
//! [`StreamAccumulator`] collects those events into a complete [`Message`].
//!
//! Streaming allows the framework to process model output incrementally —
//! displaying text as it arrives, detecting tool invocations as soon as
//! the part starts, and reporting token usage without waiting for the
//! full response. Essential for responsive agent behavior.
//!
//! # Stream Lifecycle
//!
//! The streaming protocol follows this event sequence:
//!
//! ```text
//! MessageStart → [PartStart → IndexedDelta* → PartStop]* → MessageDelta → MessageStop
//! ```
//!
//! [`Ping`](StreamEvent::Ping) events may appear at any point in the stream and should be
//! ignored by consumers.
//!
//! # Provided Types
//!
//! - **[`StreamEvent`]** — Top-level enum for every SSE event type.
//! - **[`StreamAccumulator`]** — Stateful builder that turns events into a [`Message`].
//! - **[`StreamStopReason`]** — Why the model stopped generating tokens.
//! - **[`Usage`]** — Token consumption statistics.
//! - **[`DeltaPart`]** — Incremental content payload (text, tool JSON, or partial JSON).
//! - **[`IndexedDelta`]** — An indexed [`DeltaPart`] carrying the part position.
//! - **[`MessageStart`]** / **[`MessageDelta`]** — Boundary events with metadata.
//!
//! # Sub-modules
//!
//! - **`handler`** — `handler::StreamHandler` with retry, timeout,
//!   and fallback for resilient streaming.
//!
//! # Quick Start
//!
//! ```rust
//! use loopctl::stream::{StreamAccumulator, StreamEvent, StreamStopReason};
//!
//! let mut acc = StreamAccumulator::new();
//!
//! // Feed events as they arrive from the SSE connection
//! for event in std::iter::empty::<StreamEvent>() {
//!     acc.process(&event).unwrap();
//! }
//!
//! // Get usage before building (build consumes the accumulator)
//! let _usage = acc.usage();
//! let message = acc.build();
//! ```

use crate::message::{Message, MessagePart};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

#[cfg(feature = "streaming")]
pub mod handler;
pub mod rate_limit;
pub mod repetition;

#[cfg(feature = "streaming")]
pub use handler::{DetectedRateLimit, RateLimitConfig, RateLimitKind};
pub use rate_limit::{RateLimiter, TokenBucket};

/// Errors that can occur during stream event processing.
///
/// Returned by [`StreamAccumulator::process`] when an event cannot be
/// handled correctly — for example, when accumulated tool-call JSON
/// is malformed at [`PartStop`](StreamEvent::PartStop) time.
#[derive(Debug)]
#[non_exhaustive]
pub enum StreamError {
    /// The concatenated tool-call input JSON could not be parsed.
    ///
    /// Contains the original [`serde_json::Error`] from the parse attempt
    /// and the raw input string that failed.
    InvalidToolInputJson(serde_json::Error, String),
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StreamError::InvalidToolInputJson(err, raw) => {
                write!(f, "invalid tool input JSON: {err} (raw_len={})", raw.len())
            }
        }
    }
}

impl std::error::Error for StreamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StreamError::InvalidToolInputJson(err, _) => Some(err),
        }
    }
}

/// An event from a streaming LLM API response.
///
/// Events follow the SSE (Server-Sent Events) protocol used by
/// LLM APIs and compatible providers. Each variant
/// corresponds to one of the documented event types emitted during
/// a streaming response.
///
/// Consumers typically match on these variants to drive UI updates
/// or feed them into a [`StreamAccumulator`] to reconstruct the full
/// [`Message`].
///
/// # Lifecycle
///
/// ```text
/// MessageStart
///   → PartStart
///     → IndexedDelta (repeated)
///   → PartStop
///   → ... more parts ...
/// → MessageDelta
/// → MessageStop
/// ```
///
/// # Handling
///
/// Most consumers only need to handle a few variants:
/// - [`IndexedDelta`](Self::IndexedDelta) — for real-time text display.
/// - [`MessageStart`](Self::MessageStart) — to capture model metadata.
/// - [`MessageDelta`](Self::MessageDelta) — to get the stop reason and usage.
/// - [`MessageStop`](Self::MessageStop) — to know the stream is complete.
///
/// # Example
///
/// ```rust
/// use loopctl::stream::{StreamEvent, DeltaPart, IndexedDelta};
///
/// let event = StreamEvent::MessageStop; // placeholder
/// match event {
///     StreamEvent::MessageStart(_start) => {
///         // println!("Model: {}", start.message.model);
///     }
///     StreamEvent::IndexedDelta(delta) => {
///         if let DeltaPart::Text { text } = &delta.delta {
///             let _text: &str = text;
///         }
///     }
///     StreamEvent::MessageStop => { /* println!("[done]") */ }
///     _ => {}
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    /// The start of a new message from the API.
    ///
    /// Always the first event in a stream. Contains the message's
    /// metadata (ID, model, role). Use it to initialize any
    /// state that depends on the model or message ID before
    /// content begins arriving.
    MessageStart(MessageStart),

    /// The start of a new part within the response.
    ///
    /// Emitted before any [`IndexedDelta`] events for this part.
    /// May contain a partial [`MessagePart`] for tool-call parts
    /// where the `id` and `name` are known upfront. For text parts,
    /// the [`PartStart::part`] field carries an empty text part; `None` marks a reasoning lane.
    PartStart(PartStart),

    /// A delta (incremental update) for the current part.
    ///
    /// Carries a [`DeltaPart`] payload — either text to append,
    /// JSON input for a tool invocation, or raw tool-call data.
    /// Multiple deltas may arrive for a single part before
    /// [`PartStop`](StreamEvent::PartStop) signals
    /// the part is complete.
    IndexedDelta(IndexedDelta),

    /// The end of the current part.
    ///
    /// Signals that all [`IndexedDelta`] events for this part have been
    /// sent. The `index` names the lane being closed, as carried by the
    /// matching [`PartStart`](StreamEvent::PartStart) — the accumulator
    /// closes the open slot carrying that index (the first such slot when
    /// two lanes share an index; each flushes by its own kind, so the
    /// contents survive regardless of which one closes first). `None`
    /// (third-party emitters, and events serialized before the index
    /// existed) closes the oldest open slot, the legacy FIFO behavior.
    /// Consumers should finalize the in-progress part (e.g. parse
    /// accumulated JSON for tool-call parts) when this event is received.
    PartStop {
        /// Index of the lane being closed, as carried by the matching
        /// [`PartStart`](StreamEvent::PartStart).
        ///
        /// `None` closes the oldest open slot (legacy FIFO behavior).
        #[serde(default)]
        index: Option<usize>,
    },

    /// A delta update for the message itself (contains stop reason).
    ///
    /// Emitted after all parts are complete. Carries the
    /// [`StreamStopReason`] and final [`Usage`] statistics. Use
    /// [`StreamStopReason::from_api_str`] to parse the stop reason
    /// from the raw string in [`MessageDeltaPayload`].
    MessageDelta(MessageDelta),

    /// The end of the message stream.
    ///
    /// Always the last event (before any trailing pings). No payload.
    /// Consumers should treat this as the signal that the full
    /// response is complete.
    MessageStop,

    /// A keep-alive ping from the API server.
    ///
    /// May appear at any point during the stream. Consumers should
    /// ignore this event; it exists solely to prevent connection
    /// timeouts on long-running requests. The [`StreamAccumulator`]
    /// silently skips pings during [`process`](StreamAccumulator::process).
    Ping,
}

/// The start of a new message from the API.
///
/// Wraps [`MessageMetadata`] and is always the first event in a
/// streaming response. Use it to capture the model name and message
/// ID before content begins arriving.
///
/// # Construction
///
/// Typically deserialized from the SSE stream rather than constructed
/// manually. The API always provides `id`, `role`, and `model` fields.
///
/// # Example
///
/// ```rust
/// use loopctl::stream::{MessageStart, MessageMetadata};
///
/// let start = MessageStart {
///     message: MessageMetadata {
///         id: "msg_abc123".to_string(),
///         role: "assistant".to_string(),
///         model: "llm-70b".to_string(),
///     },
/// };
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageStart {
    /// Metadata about the message being streamed.
    ///
    /// Contains the server-assigned message ID, the role (always
    /// `"assistant"` for streaming responses), and the model name.
    pub message: MessageMetadata,
}

/// Metadata about a message from the API.
///
/// Carries identifying information for the streaming response: the
/// message ID, the role, and the model that produced it. Embedded
/// inside [`MessageStart`] and accessible before any content arrives.
///
/// # Fields
///
/// - [`id`](Self::id) — Unique per response, useful for logging and correlation.
/// - [`role`](Self::role) — Always `"assistant"` for streaming responses.
/// - [`model`](Self::model) — The model identifier (e.g. `"llm-4-turbo"`).
///
/// # Example
///
/// ```rust
/// use loopctl::stream::MessageMetadata;
///
/// let meta = MessageMetadata {
///     id: "msg_abc123".to_string(),
///     role: "assistant".to_string(),
///     model: "llm-4-turbo".to_string(),
/// };
/// assert_eq!(meta.role, "assistant");
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageMetadata {
    /// The server-assigned message ID (e.g. `"msg_abc123"`).
    ///
    /// Unique per response. Useful for logging, correlation, and
    /// debugging specific API interactions. The format may vary
    /// between API versions.
    pub id: String,

    /// The role of the message sender.
    ///
    /// Always `"assistant"` for streaming responses from the API.
    /// See [`Role`](crate::message::Role) for the typed equivalent
    /// used elsewhere in the framework.
    pub role: String,

    /// The model that generated the response (e.g. `"llm-4-turbo"`).
    ///
    /// Useful for logging, debugging, and routing decisions when
    /// multiple models are in use. The [`StreamAccumulator`] captures
    /// this value from the [`MessageStart`](StreamEvent::MessageStart)
    /// event.
    pub model: String,
}

/// The start of a new part within the response.
///
/// Emitted once per part, before any [`IndexedDelta`]
/// events. The `part` field may be `None` for text parts
/// (where the type is inferred from deltas) or `Some` for tool-call
/// parts where the `id` and `name` are known upfront.
///
/// # Example
///
/// ```rust
/// use loopctl::stream::PartStart;
/// use loopctl::message::MessagePart;
/// use serde_json::Value;
///
/// // Text part start — carries an empty text part
/// let text_start = PartStart { index: 0, part: Some(MessagePart::text("")) };
///
/// // Tool-call part start — id and name are provided
/// let tool_start = PartStart {
///     index: 1,
///     part: Some(MessagePart::tool_call("tool_1", "read_file", Value::Null)),
/// };
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartStart {
    /// Zero-based index of this part within the message.
    ///
    /// Assigned by the API and used, together with the lane's kind,
    /// to correlate [`IndexedDelta`] events with the correct slot:
    /// indices may be reused across text, thinking, and tool lanes
    /// (a text lane and a first tool call can both carry index 0),
    /// so a slot is identified by the pair, not the index alone.
    pub index: usize,

    /// The part, if known at start time.
    ///
    /// `Some` for tool-call parts (so the `id` and `name` are
    /// available immediately) and for text parts (an empty text
    /// part — the lane's kind is fixed here, not inferred from
    /// later deltas). `None` marks a reasoning lane, which
    /// accumulates [`Thinking`] fragments and flushes them as a
    /// thinking [`MessagePart`] on close. The
    /// [`StreamAccumulator`] uses this to pick the
    /// slot's kind and to seed the tool ID and name before deltas
    /// arrive.
    ///
    /// [`Thinking`]: crate::stream::DeltaPart::Thinking
    pub part: Option<MessagePart>,
}

/// A delta (incremental update) for the current part.
///
/// Carries a [`DeltaPart`] payload that should be appended to the
/// in-progress part identified by [`index`](Self::index) together
/// with the lane kind matching the payload — indices may be reused
/// across text, thinking, and tool lanes, and the
/// [`StreamAccumulator`] routes by that pair. Multiple deltas may
/// arrive for a single part.
///
/// # Example
///
/// ```rust
/// use loopctl::stream::{IndexedDelta, DeltaPart};
///
/// let delta = IndexedDelta {
///     index: 0,
///     delta: DeltaPart::Text { text: "Hello".to_string() },
/// };
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexedDelta {
    /// Zero-based index of the part being updated.
    ///
    /// Matches the [`index`](PartStart::index) from the
    /// corresponding [`PartStart`] event. Deltas sharing an index
    /// may belong to different lanes when the index is reused
    /// across kinds; the payload's kind disambiguates.
    pub index: usize,

    /// The incremental content to append.
    ///
    /// See [`DeltaPart`] for the possible payload types. The
    /// [`StreamAccumulator`] routes each fragment to the open slot
    /// matching this event's `index` and the payload's lane kind,
    /// appending it to that slot's buffer.
    pub delta: DeltaPart,
}

/// A delta (incremental update) for content within a streaming response.
///
/// Each variant represents a different kind of incremental data that
/// the API sends. Consumers should append the payload to the
/// appropriate in-progress part.
///
/// `#[non_exhaustive]` so the framework can add content kinds (e.g.
/// `Image`/`Audio`) without breaking downstream `match`es. Downstream code
/// that matches on `DeltaPart` MUST include a wildcard arm.
///
/// # Variants
///
/// - [`Text`](Self::Text) — Append to the text buffer for text parts.
/// - [`ToolCall`](Self::ToolCall) — Append to the JSON buffer for tool-call parts.
/// - [`InputJson`](Self::InputJson) — Append to the JSON buffer (raw string form).
/// - [`Thinking`](Self::Thinking) — Append to the reasoning buffer for separate
///   display; not part of the assistant's visible text.
///
/// # Example
///
/// ```rust
/// use loopctl::stream::DeltaPart;
///
/// let delta_content = DeltaPart::Text { text: "hello".to_string() };
/// let mut buffer = String::new();
/// let mut json_buf = String::new();
/// match &delta_content {
///     DeltaPart::Text { text } => buffer.push_str(text),
///     DeltaPart::InputJson { partial_json } => json_buf.push_str(partial_json),
///     DeltaPart::ToolCall { partial_json } => {
///         if let Some(s) = partial_json.as_str() {
///             json_buf.push_str(s);
///         }
///     }
///     DeltaPart::Thinking { .. } => {
///         // Reasoning deltas accumulate into the message's Thinking part;
///         // live display goes through on_thinking_delta.
///     }
///     _ => {}
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
#[non_exhaustive]
pub enum DeltaPart {
    /// Text delta — append to the existing text content.
    ///
    /// Emitted for text parts. Each delta contains a
    /// small fragment of the final text output.
    ///
    /// Serialized as `"type":"text_delta"` with a `"text"` field.
    #[serde(rename = "text_delta")]
    Text {
        /// The text fragment to append.
        ///
        /// Each fragment is a small piece of the complete text.
        /// Concatenate all fragments in order to reconstruct the
        /// full text content for this part.
        text: String,
    },

    /// Tool-call input delta — append to the JSON input.
    ///
    /// Emitted for tool-call parts. Each delta contains
    /// a fragment of the tool's JSON input, which should be
    /// concatenated and parsed once [`PartStop`](StreamEvent::PartStop) arrives.
    ///
    /// Serialized as `"type":"tool_call_delta"` with a `"partial_json"` field.
    #[serde(rename = "tool_call_delta")]
    ToolCall {
        /// A JSON value fragment to append to the tool input.
        ///
        /// Typically a string that forms part of the final JSON
        /// when concatenated with all prior deltas. Use
        /// [`serde_json::from_str`] on the concatenated result
        /// after the part completes.
        partial_json: Value,
    },

    /// Partial JSON input delta — append to the tool input buffer.
    ///
    /// Similar to [`ToolCall`](Self::ToolCall) but carries a raw
    /// string fragment rather than a JSON value. Concatenate all
    /// fragments and parse as JSON when the part ends.
    ///
    /// Serialized as `"type":"input_json_delta"` with a `"partial_json"` field.
    #[serde(rename = "input_json_delta")]
    InputJson {
        /// A raw JSON string fragment to append.
        ///
        /// Concatenate all `partial_json` strings from consecutive
        /// [`InputJson`](Self::InputJson) deltas for the same content
        /// part, then parse the combined string as JSON once
        /// [`PartStop`](StreamEvent::PartStop) is received.
        partial_json: String,
    },

    /// Thinking/reasoning delta — append to a reasoning buffer for separate
    /// display. NOT part of the assistant's visible text.
    ///
    /// Emitted by reasoning models (Claude extended-thinking, DeepSeek-R1,
    /// OpenAI o-series). The [`StreamAccumulator`] carries a non-empty
    /// thinking lane into a [`MessagePart::Thinking`] on the built
    /// [`Message`] (visible text stays separate); live consumption goes
    /// through
    /// [`on_thinking_delta`](crate::observer::LoopObserver::on_thinking_delta).
    /// An empty `text` arrives when the delta carries something other
    /// than displayable reasoning — a redacted block's opaque payload
    /// (e.g. Anthropic `redacted_thinking`, in `redacted`) or a block
    /// signature; render a placeholder rather than the empty string.
    ///
    /// Serialized as `"type":"thinking_delta"` with a `"text"` field, plus
    /// `"signature"`/`"redacted"` fields only when carried.
    #[serde(rename = "thinking_delta")]
    Thinking {
        /// The reasoning text fragment to append.
        ///
        /// Concatenate in arrival order per turn to reconstruct the full
        /// reasoning trace. Empty string when the delta carries something
        /// other than displayable reasoning — a redacted block's opaque
        /// payload (in `redacted`) or a block signature; consumers should
        /// render a placeholder, not the empty string.
        text: String,

        /// The provider's signature over the finished reasoning block.
        ///
        /// Anthropic attaches one `signature_delta` at the end of a
        /// thinking block; it rides a delta of its own with empty `text`,
        /// the accumulator latches it, and replaying the turn's thinking
        /// natively requires sending it back unchanged. `None` on every
        /// text fragment.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,

        /// The opaque payload of a redacted reasoning block.
        ///
        /// Anthropic delivers `redacted_thinking` blocks complete in the
        /// block start; the payload rides a delta of its own with empty
        /// `text`, and continuation requests must return it verbatim.
        /// `None` everywhere else.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        redacted: Option<String>,
    },
}

/// Reason why the model stopped generating tokens.
///
/// Streaming / API-level stop reason returned by the LLM
/// provider in the [`MessageDelta`] event. Differs from the
/// agent-level `StopReason` which is used in `TurnResult`.
///
/// Use [`should_continue_tool_loop`](Self::should_continue_tool_loop)
/// to decide whether the agent should execute tools and continue the
/// conversation loop.
///
/// # Parsing
///
/// Convert from/to API strings using [`from_api_str`](Self::from_api_str)
/// and [`to_api_str`](Self::to_api_str). The known values are:
/// `"tool_call"`, `"max_tokens"`, `"stop_sequence"`, and `"end_turn"`.
///
/// # Example
///
/// ```rust
/// use loopctl::stream::StreamStopReason;
///
/// let reason = StreamStopReason::from_api_str("tool_call").unwrap();
/// assert!(reason.should_continue_tool_loop());
///
/// let reason = StreamStopReason::from_api_str("end_turn").unwrap();
/// assert!(!reason.should_continue_tool_loop());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum StreamStopReason {
    /// The model decided to invoke a tool.
    ///
    /// Indicates the agent should execute the tool and continue the
    /// conversation loop with the tool result. The tool-call parts
    /// in the response contain the invocation details.
    ///
    /// See [`should_continue_tool_loop`](Self::should_continue_tool_loop).
    ToolCall,

    /// The model reached the configured maximum token limit.
    ///
    /// The response was truncated because the model produced `max_tokens` of
    /// output before finishing. The caller may want to request continuation or
    /// raise the provider's max-tokens limit.
    MaxTokens,

    /// The model hit a configured stop sequence.
    ///
    /// The response ended because it matched one of the stop
    /// sequences provided in the request. Uncommon in
    /// typical agent usage.
    StopSequence,

    /// The model completed its turn naturally.
    ///
    /// The model finished generating its response without hitting
    /// any limits or invoking tools. Normal end-of-turn
    /// signal for non-tool responses.
    EndTurn,

    /// The provider paused the turn mid-way and expects another request
    /// carrying what it returned — Anthropic's `pause_turn` with server
    /// tools.
    ///
    /// Not an ending and not a tool call: the provider stopped to let the
    /// host continue, and the blocks it returned belong on the next request
    /// beside the same tool definitions. This crate does not yet issue
    /// that continuation, so a turn that ends this way fails with
    /// [`PausedTurn`](crate::error::LoopError::PausedTurn) rather than
    /// completing on a partial answer that reads as whole: the error
    /// carries the response the turn assembled and the usage it was billed
    /// for, so the host that continues the turn itself has what it sends,
    /// and the turn-end event reports this stop reason.
    PauseTurn,
}

impl StreamStopReason {
    /// Parse a stop reason from the provider's API string representation.
    ///
    /// Called in two places: when deserializing [`MessageDeltaPayload`]
    /// streaming events, and when each provider's `build_response` maps its
    /// native finish/stop field on the non-streaming path. Returns `None` for
    /// unrecognized strings, which may indicate a new API version has
    /// introduced additional stop reasons.
    ///
    /// `"tool_use"` is accepted as an alias for `"tool_call"` because Anthropic
    /// reports a tool-invocation stop reason as `"tool_use"` while OpenAI uses
    /// `"tool_calls"` (handled directly in the OpenAI provider) — both map to
    /// [`ToolCall`](Self::ToolCall).
    ///
    /// # Returns
    ///
    /// `Some(Self)` for known values, `None` for unrecognized strings.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::StreamStopReason;
    ///
    /// assert_eq!(StreamStopReason::from_api_str("tool_call"), Some(StreamStopReason::ToolCall));
    /// assert_eq!(StreamStopReason::from_api_str("tool_use"), Some(StreamStopReason::ToolCall));
    /// assert_eq!(
    ///     StreamStopReason::from_api_str("pause_turn"),
    ///     Some(StreamStopReason::PauseTurn)
    /// );
    /// assert_eq!(StreamStopReason::from_api_str("unknown"), None);
    /// ```
    #[must_use]
    pub fn from_api_str(s: &str) -> Option<Self> {
        match s {
            "tool_call" | "tool_use" => Some(Self::ToolCall),
            "max_tokens" => Some(Self::MaxTokens),
            "stop_sequence" => Some(Self::StopSequence),
            "end_turn" => Some(Self::EndTurn),
            "pause_turn" => Some(Self::PauseTurn),
            _ => None,
        }
    }

    /// Convert to the API string representation.
    ///
    /// Called when serializing a [`StreamStopReason`] back into an
    /// API-compatible string (e.g. for logging or request building).
    /// The returned string is a static `&'static str` — no allocation
    /// is performed.
    ///
    /// # Returns
    ///
    /// A static string matching the API's expected value.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::StreamStopReason;
    ///
    /// assert_eq!(StreamStopReason::ToolCall.to_api_str(), "tool_call");
    /// assert_eq!(StreamStopReason::EndTurn.to_api_str(), "end_turn");
    /// assert_eq!(StreamStopReason::PauseTurn.to_api_str(), "pause_turn");
    /// ```
    #[must_use]
    pub fn to_api_str(self) -> &'static str {
        match self {
            Self::ToolCall => "tool_call",
            Self::MaxTokens => "max_tokens",
            Self::StopSequence => "stop_sequence",
            Self::EndTurn => "end_turn",
            Self::PauseTurn => "pause_turn",
        }
    }

    /// Check whether the agent should continue the tool-execution loop.
    ///
    /// Called after each streaming response completes to decide if the
    /// agent should execute the requested tools and send another request.
    /// Returns `true` only for [`ToolCall`](Self::ToolCall), which means
    /// the model has emitted one or more tool-call parts that
    /// need to be executed.
    ///
    /// # Returns
    ///
    /// `true` if the stop reason is [`ToolCall`](Self::ToolCall),
    /// `false` otherwise.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::StreamStopReason;
    ///
    /// let reason = StreamStopReason::ToolCall;
    /// if reason.should_continue_tool_loop() {
    ///     // Execute tools and continue the conversation
    /// }
    /// ```
    #[must_use]
    pub fn should_continue_tool_loop(self) -> bool {
        matches!(self, Self::ToolCall)
    }
}

impl Default for StreamStopReason {
    /// The absent-field stand-in: a response that stopped on its own.
    ///
    /// Matches the wire layer's precedent for a missing or unrecognized
    /// stop-reason field — an event stream that never says why it stopped
    /// is treated as a natural end of turn. This is also the value a
    /// [`Turn`](crate::engine::core::Turn) serialized before the
    /// [`stop_reason`](crate::engine::core::Turn::stop_reason) field existed
    /// deserializes with, and the value turn-end events carry when a turn
    /// failed before the model finished.
    fn default() -> Self {
        Self::EndTurn
    }
}

/// A delta update for the message, typically emitted at the end of the stream.
///
/// Carries the final [`StreamStopReason`] (why the model stopped) and
/// the cumulative [`Usage`] statistics for the entire request. Emitted
/// after all parts are complete but before [`MessageStop`](StreamEvent::MessageStop).
///
/// # Example
///
/// ```rust
/// use loopctl::stream::{MessageDelta, MessageDeltaPayload, Usage};
///
/// let delta = MessageDelta {
///     delta: MessageDeltaPayload { stop_reason: Some("end_turn".to_string()) },
///     usage: Some(Usage::new(100, 50)),
/// };
/// ```
///
/// # Relationship to [`MessageDeltaPayload`]
///
/// The [`delta`](Self::delta) field contains the stop reason string,
/// while the [`usage`](Self::usage) field carries token counts. Together
/// they provide the final summary of the streaming response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageDelta {
    /// The delta details containing the stop reason.
    ///
    /// See [`MessageDeltaPayload`] for the payload structure. Use
    /// [`StreamStopReason::from_api_str`] to parse the stop reason string
    /// into a typed enum.
    pub delta: MessageDeltaPayload,

    /// Token usage statistics for this request.
    ///
    /// `Some` when the API reports usage; `None` if usage data
    /// is not available or not yet received. See [`Usage`].
    /// Typically populated in the final `MessageDelta` event
    /// and reflects cumulative token consumption for the entire request.
    pub usage: Option<Usage>,
}

/// The delta details within a [`MessageDelta`] event.
///
/// Contains the stop reason string that explains why the model
/// finished generating. Parse it with
/// [`StreamStopReason::from_api_str`] to get a typed value.
///
/// # Example
///
/// ```rust
/// use loopctl::stream::{MessageDeltaPayload, StreamStopReason};
///
/// let delta = MessageDeltaPayload { stop_reason: Some("tool_call".to_string()) };
/// if let Some(s) = &delta.stop_reason {
///     let reason = StreamStopReason::from_api_str(s);
///     assert_eq!(reason, Some(StreamStopReason::ToolCall));
/// }
/// ```
///
/// # Known Values
///
/// The API may return `"tool_call"`, `"max_tokens"`, `"stop_sequence"`,
/// or `"end_turn"`. Unrecognized values will cause
/// [`StreamStopReason::from_api_str`] to return `None`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageDeltaPayload {
    /// Why the model stopped generating, as a raw string.
    ///
    /// Use [`StreamStopReason::from_api_str`] to parse this into
    /// a typed enum. May be `None` if the API did not provide a
    /// stop reason (e.g. on error or incomplete responses).
    pub stop_reason: Option<String>,
}

/// Token usage statistics from an API response.
///
/// Tracks input and output token counts for a single streaming
/// request, plus the cache and reasoning detail classes providers
/// report alongside them. Returned in the [`MessageDelta`] event at the
/// end of the stream. Use [`total_tokens`](Self::total_tokens) for the
/// combined count.
///
/// # Detail classes and where they come from
///
/// Every detail field uses `0` to mean *not reported* — a provider that
/// reports nothing is indistinguishable from one that reports an empty
/// class, and cost displays must treat `0` as "no data", never as a
/// measured zero. Each class is a subset of its base count, never
/// additional to it:
///
/// | Field | OpenAI-compatible | Anthropic | Gemini | Bedrock |
/// |---|---|---|---|---|
/// | [`cached_input_tokens`](Self::cached_input_tokens) | `prompt_tokens_details.cached_tokens` | `cache_read_input_tokens` | `cachedContentTokenCount` | `cacheReadInputTokens` (Converse) / `cache_read_input_tokens` (Anthropic shape) |
/// | [`cache_write_tokens`](Self::cache_write_tokens) | — | `cache_creation_input_tokens` | — | `cacheWriteInputTokens` (Converse) / `cache_creation_input_tokens` (Anthropic shape) |
/// | [`reasoning_tokens`](Self::reasoning_tokens) | `completion_tokens_details.reasoning_tokens` | — | `thoughtsTokenCount` | — |
///
/// The Anthropic wire family reports its input count *excluding* cache
/// traffic, so its conversions normalize `input_tokens` to raw input +
/// cache read + cache write; the OpenAI and Gemini families already
/// include the cached share in the prompt count, and their conversions
/// report it as-is. Either way the conversation's prompt total **is**
/// `input_tokens` — summing the detail fields on top of it
/// double-counts.
///
/// # Default
///
/// The [`Default`] implementation produces zeroed counters,
/// which is useful for initializing accumulators before the first
/// usage data arrives.
///
/// # Example
///
/// ```rust
/// use loopctl::stream::Usage;
///
/// let usage = Usage::new(150, 75);
/// assert_eq!(usage.input_tokens, 150);
/// assert_eq!(usage.output_tokens, 75);
/// assert_eq!(usage.total_tokens(), 225);
/// ```
/// `#[non_exhaustive]` so fields can be added in minor
/// releases — construct through [`new`](Self::new); struct
/// literals compile only inside the crate.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Usage {
    /// Number of tokens in the input prompt.
    ///
    /// Includes the system prompt, conversation history, and any
    /// tool definitions sent with the request. Defaults to `0`
    /// when constructed via [`Default::default`].
    pub input_tokens: u32,

    /// Number of tokens in the output completion.
    ///
    /// Includes all generated text and tool-call parts produced by
    /// the model. Defaults to `0` when constructed via
    /// [`Default::default`].
    pub output_tokens: u32,

    /// Number of input tokens served from the provider's prompt cache.
    ///
    /// Providers that cache the prompt prefix report how much of
    /// [`input_tokens`](Self::input_tokens) was read from cache instead
    /// of re-processed (Anthropic's `cache_read_input_tokens`, OpenAI's
    /// `prompt_tokens_details.cached_tokens`, Gemini's
    /// `cachedContentTokenCount`); providers that do not report a cached
    /// share leave this at `0`. The count is a subset of
    /// `input_tokens`, never additional to it — where a provider's raw
    /// input count already includes cached traffic (OpenAI, Gemini), it
    /// is reported as-is, and where it excludes it (Anthropic's
    /// `input_tokens` carries neither the cache reads nor the
    /// cache-creation spend), the conversion normalizes the input total
    /// before constructing this type, so the subset invariant holds for
    /// every provider. Defaults to `0` when constructed via
    /// [`Default::default`] or [`new`](Self::new); `0` also means
    /// "not reported" — a provider that reports nothing is
    /// indistinguishable from one that reports an empty cache, which is
    /// the crate-wide convention for usage detail.
    #[serde(default)]
    pub cached_input_tokens: u32,

    /// Number of tokens written to the provider's prompt cache this turn.
    ///
    /// The cache-creation pricing class (Anthropic's
    /// `cache_creation_input_tokens`, Bedrock Converse's
    /// `cacheWriteInputTokens`) — the spend of making the next turn's
    /// reads cheap, distinct from the read share carried by
    /// [`cached_input_tokens`](Self::cached_input_tokens). Like the read
    /// share it is a subset of `input_tokens`, never additional to it:
    /// conversions on the Anthropic wire family fold it into the
    /// normalized input total. OpenAI and Gemini report no cache-write
    /// class, so the field stays `0` there — unreported, not zero-known.
    /// Defaults to `0` when constructed via [`Default::default`] or
    /// [`new`](Self::new).
    #[serde(default)]
    pub cache_write_tokens: u32,

    /// Number of reasoning ("thinking") tokens inside the output.
    ///
    /// Thinking models report the share of the completion they spent
    /// reasoning before answering (OpenAI's
    /// `completion_tokens_details.reasoning_tokens`, Gemini's
    /// `thoughtsTokenCount`). The count is a subset of
    /// [`output_tokens`](Self::output_tokens), never additional to it —
    /// a turn that reports 90 output tokens of which 64 were reasoning
    /// carries 90 here, not 154. The Anthropic Messages usage object
    /// reports no reasoning class, so the field stays `0` there —
    /// unreported, not zero-known. Defaults to `0` when constructed via
    /// [`Default::default`] or [`new`](Self::new).
    #[serde(default)]
    pub reasoning_tokens: u32,
}

impl Usage {
    /// Create a new usage instance with the given token counts.
    ///
    /// Called when constructing usage data from API response fields
    /// or when building test fixtures. For a zeroed instance, use
    /// [`Default::default`] instead.
    ///
    /// # Parameters
    ///
    /// - `input_tokens` — Tokens consumed by the prompt.
    /// - `output_tokens` — Tokens produced by the model.
    ///
    /// # Returns
    ///
    /// A [`Usage`] instance with the specified counts.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::Usage;
    ///
    /// let usage = Usage::new(100, 50);
    /// assert_eq!(usage.total_tokens(), 150);
    /// ```
    #[must_use]
    pub fn new(input_tokens: u32, output_tokens: u32) -> Self {
        Self {
            input_tokens,
            output_tokens,
            cached_input_tokens: 0,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
        }
    }

    /// Attach a cached share to an existing usage instance.
    ///
    /// Sets [`cached_input_tokens`](Self::cached_input_tokens) — the
    /// portion of the input the provider reported as served from its
    /// prompt cache, a subset of the input count already carried. Use
    /// after [`new`](Self::new) when a response reports the cached share
    /// alongside the totals.
    ///
    /// # Parameters
    ///
    /// - `cached_input_tokens` — Input tokens read from the prompt
    ///   cache.
    ///
    /// # Returns
    ///
    /// A [`Usage`] instance with the cached count set.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::Usage;
    ///
    /// let usage = Usage::new(1000, 50).with_cached_input(900);
    /// assert_eq!(usage.cached_input_tokens, 900);
    /// assert_eq!(usage.input_tokens, 1000);
    /// ```
    #[must_use]
    pub fn with_cached_input(mut self, cached_input_tokens: u32) -> Self {
        self.cached_input_tokens = cached_input_tokens;
        self
    }

    /// Attach a cache-write spend to an existing usage instance.
    ///
    /// Sets [`cache_write_tokens`](Self::cache_write_tokens) — the
    /// tokens the provider stored into its prompt cache this turn, a
    /// subset of the input count already carried and the pricing class
    /// that makes the next turn's reads cheap. Use after
    /// [`new`](Self::new) when a response reports the creation spend
    /// alongside the totals.
    ///
    /// # Parameters
    ///
    /// - `cache_write_tokens` — Input tokens written to the prompt
    ///   cache.
    ///
    /// # Returns
    ///
    /// A [`Usage`] instance with the cache-write count set.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::Usage;
    ///
    /// let usage = Usage::new(1050, 20).with_cache_write(300);
    /// assert_eq!(usage.cache_write_tokens, 300);
    /// assert_eq!(usage.input_tokens, 1050);
    /// ```
    #[must_use]
    pub fn with_cache_write(mut self, cache_write_tokens: u32) -> Self {
        self.cache_write_tokens = cache_write_tokens;
        self
    }

    /// Attach a reasoning share to an existing usage instance.
    ///
    /// Sets [`reasoning_tokens`](Self::reasoning_tokens) — the share of
    /// the output the model spent reasoning before answering, a subset
    /// of the output count already carried (never added to it). Use
    /// after [`new`](Self::new) when a thinking model reports its
    /// reasoning spend.
    ///
    /// # Parameters
    ///
    /// - `reasoning_tokens` — Output tokens spent reasoning.
    ///
    /// # Returns
    ///
    /// A [`Usage`] instance with the reasoning count set.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::Usage;
    ///
    /// let usage = Usage::new(100, 90).with_reasoning(64);
    /// assert_eq!(usage.reasoning_tokens, 64);
    /// assert_eq!(usage.output_tokens, 90);
    /// ```
    #[must_use]
    pub fn with_reasoning(mut self, reasoning_tokens: u32) -> Self {
        self.reasoning_tokens = reasoning_tokens;
        self
    }

    /// Total tokens consumed (input + output).
    ///
    /// Convenience method for cost estimation and logging. Sums
    /// [`input_tokens`](Self::input_tokens) and
    /// [`output_tokens`](Self::output_tokens).
    ///
    /// # Returns
    ///
    /// The sum of input and output token counts.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::Usage;
    ///
    /// let usage = Usage::new(100, 50);
    /// assert_eq!(usage.total_tokens(), 150);
    /// ```
    #[must_use]
    pub fn total_tokens(self) -> u32 {
        self.input_tokens.saturating_add(self.output_tokens)
    }
}

/// Accumulates streaming events into a complete [`Message`].
///
/// Stateful builder that tracks the progress of a streaming
/// response as [`StreamEvent`]s arrive and assembles the final
/// [`Message`] once all events have been processed.
///
/// Call [`process`](Self::process) for each event as it arrives, then
/// call [`build`](Self::build) to consume the accumulator and produce
/// the final message. Token usage can be retrieved at any time via
/// [`usage`](Self::usage).
///
/// # Example
///
/// ```rust
/// use loopctl::stream::{StreamAccumulator, StreamEvent};
///
/// let mut acc = StreamAccumulator::new();
///
/// for event in std::iter::empty::<StreamEvent>() {
///     acc.process(&event).unwrap();
/// }
///
/// let _usage = acc.usage();
/// let message = acc.build();
/// ```
///
/// # Default
///
/// The [`Default`] implementation produces an empty accumulator with
/// no parts, no text, no tool data, and no usage — equivalent to
/// calling [`new`](Self::new).
#[derive(Debug, Default)]
pub struct StreamAccumulator {
    /// Fully assembled parts flushed by [`PartStop`](StreamEvent::PartStop).
    ///
    /// Each entry is a finished [`MessagePart`] produced when a
    /// [`PartStop`](StreamEvent::PartStop) closes one of the entries in
    /// [`open`](Self::open). These are the parts returned by
    /// [`build`](Self::build).
    completed: Vec<MessagePart>,

    /// Parts currently receiving deltas, in [`PartStart`] arrival order.
    ///
    /// A provider may keep several parts open at once — for example,
    /// OpenAI streams parallel tool calls by interleaving argument
    /// fragments across distinct `index` values and only closing them
    /// all at the terminal `finish_reason`. Each
    /// [`PartStart`](StreamEvent::PartStart) pushes a new slot;
    /// [`IndexedDelta`](StreamEvent::IndexedDelta) routes to the slot
    /// matching both its `index` and its lane kind;
    /// [`PartStop`](StreamEvent::PartStop) closes the slot its `index`
    /// names, or the oldest open slot when the index is `None`.
    open: Vec<OpenPart>,

    /// The model name that produced this response.
    ///
    /// Extracted from the [`MessageStart`](StreamEvent::MessageStart)
    /// event. `None` until that event is processed. Can be used for
    /// logging or routing after the stream completes.
    model: Option<String>,

    /// Token usage statistics from the response.
    ///
    /// Populated from the [`MessageDelta`](StreamEvent::MessageDelta)
    /// event. `None` until that event is processed. Access via
    /// [`usage`](Self::usage) after processing.
    usage: Option<Usage>,
}

/// Which lane an in-progress [`OpenPart`] is accumulating.
///
/// Distinguishes plain assistant text from a tool-call invocation so
/// [`PartStop`](StreamEvent::PartStop) knows which buffer to flush and
/// which [`MessagePart`] shape to build. Decided once, at
/// [`PartStart`](StreamEvent::PartStart) time, from the carried part.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum OpenPartKind {
    /// Assistant text, reconstructed from `delta.content` fragments.
    ///
    /// The default lane: a [`PartStart`](StreamEvent::PartStart) that
    /// carries a text part opens a text slot, and its buffered
    /// string becomes a [`MessagePart::Text`] on close.
    #[default]
    Text,

    /// A tool-call invocation, reconstructed from `function.arguments`
    /// fragments.
    ///
    /// The slot latches the tool `id` and `name` from
    /// [`PartStart::part`](crate::stream::PartStart::part) at open time
    /// and accumulates the raw JSON arguments string; on close it parses
    /// that string into the tool-call [`MessagePart::ToolCall`] input.
    Tool,

    /// A reasoning lane, opened by a [`PartStart`](StreamEvent::PartStart)
    /// that carries no part.
    ///
    /// The slot accumulates its fragments and flushes a
    /// [`MessagePart::Thinking`] on close when anything was accumulated.
    /// The kind exists so [`Thinking`] deltas have a lane of their own:
    /// without it, providers that index the reasoning lane alongside
    /// tool-call wire indices would let one lane's deltas land in the
    /// other's buffers.
    ///
    /// [`Thinking`]: crate::stream::DeltaPart::Thinking
    Thinking,

    /// A server-side tool's block, carried whole by the
    /// [`PartStart`](StreamEvent::PartStart) that opens it.
    ///
    /// Nothing accumulates: the slot holds the
    /// [`MessagePart::ProviderEvent`] as it arrived and flushes it
    /// unchanged on close, so a block a provider reports in one piece —
    /// Anthropic's `server_tool_use`, a Gemini grounding object — reaches
    /// the history exactly as the non-streaming path would read it.
    Event,
}

/// A single in-progress part being accumulated between open and close.
///
/// Holds the buffers for one lane — assistant text, a tool call, or a
/// reasoning lane — from the [`PartStart`](StreamEvent::PartStart) that
/// opens it to the [`PartStop`](StreamEvent::PartStop) that flushes it.
/// The [`StreamAccumulator`] keeps a [`Vec`] of these so that providers
/// which leave several parts open at once (OpenAI's interleaved parallel
/// tool calls) accumulate each one independently.
#[derive(Debug, Default)]
struct OpenPart {
    /// The `index` this slot was opened with.
    ///
    /// Copied from [`PartStart::index`](crate::stream::PartStart::index)
    /// at open time and used to route each
    /// [`IndexedDelta`](StreamEvent::IndexedDelta) fragment to the slot
    /// it belongs to. Stable for the lifetime of the slot.
    index: usize,

    /// Whether this slot accumulates assistant text or a tool call.
    ///
    /// Set once when the slot opens and never mutated; it selects which
    /// buffer the deltas append to and which [`MessagePart`] variant
    /// [`PartStop`](StreamEvent::PartStop) builds from the slot.
    kind: OpenPartKind,

    /// Buffered assistant text for a text-lane slot.
    ///
    /// Grown one fragment at a time by [`DeltaPart::Text`] deltas and
    /// flushed into a [`MessagePart::Text`] on close. Empty and unused
    /// for tool-call slots.
    text: String,

    /// Buffered reasoning state for a thinking-lane slot.
    ///
    /// `thinking` grows one fragment at a time from
    /// [`DeltaPart::Thinking`] text; `signature` and `redacted` latch
    /// once from the delta that carries them. All three flush into a
    /// [`MessagePart::Thinking`] on close. Unused for text and
    /// tool-call slots.
    thinking: String,

    /// The latched provider signature for a thinking-lane slot.
    ///
    /// Written by the single [`DeltaPart::Thinking`] delta that carries
    /// `signature`, read once at close, and carried onto the built
    /// [`MessagePart::Thinking`] so the turn's reasoning can be
    /// replayed natively. `None` for text and tool-call slots and for
    /// unsigned reasoning.
    thinking_signature: Option<String>,

    /// The latched redacted payload for a thinking-lane slot.
    ///
    /// Written by the single [`DeltaPart::Thinking`] delta that carries
    /// `redacted`, read once at close, and carried onto the built
    /// [`MessagePart::Thinking`] so a redacted block can be returned
    /// verbatim on continuation requests. `None` for every other slot.
    thinking_redacted: Option<String>,

    /// Server-assigned identifier of the tool call.
    ///
    /// Latched from [`PartStart::part`](crate::stream::PartStart::part)
    /// when the slot opens as a tool call, then carried onto the built
    /// [`MessagePart::ToolCall`] so the host can match the eventual
    /// tool result back to this call. Empty for text slots.
    tool_id: String,

    /// Name of the tool being invoked.
    ///
    /// Latched from [`PartStart::part`](crate::stream::PartStart::part)
    /// at open time and used both to detect that this is a tool-call
    /// slot (non-empty) and to label the built
    /// [`MessagePart::ToolCall`]. Empty for text slots.
    tool_name: String,

    /// The latched reasoning signature for a tool-call slot.
    ///
    /// Latched from the [`PartStart::part`](crate::stream::PartStart::part)
    /// when the opening part is a [`MessagePart::ToolCall`] carrying a
    /// signature — a dialect that attaches its reasoning continuity
    /// token to the call itself (Gemini's `thoughtSignature` riding a
    /// function-call part) — and carried onto the built part so the
    /// token survives the turn. `None` for every other slot.
    tool_signature: Option<String>,

    /// Raw JSON arguments string for a tool-call slot.
    ///
    /// Grown fragment by fragment by [`DeltaPart::InputJson`] and
    /// [`DeltaPart::ToolCall`] deltas and parsed into the
    /// [`MessagePart::ToolCall`] input when the slot closes. Empty for
    /// text slots.
    tool_input: String,

    /// The whole part an [`Event`](OpenPartKind::Event) slot carries.
    ///
    /// Set at open time from the
    /// [`PartStart::part`](crate::stream::PartStart::part) and moved out
    /// on close; `None` on every other lane.
    whole: Option<MessagePart>,
}

/// Count a thinking lane that closed with nothing to keep.
///
/// Backs `loopctl.reasoning.dropped_at_turn_end`. The lane opened at the
/// turn's start and closes at its end carrying no text, no signature, and
/// no redacted payload, so the turn joins no reasoning part to the history
/// — the one place a reasoning block is discarded at the turn boundary
/// rather than at some later request, which is why it is counted apart from
/// the reasoning-block actions the provider converters record on the way to
/// the wire.
fn record_empty_thinking_lane() {
    tracing::debug!(
        target: "loopctl::metrics",
        metric = "loopctl.reasoning.dropped_at_turn_end",
        "a thinking lane closed empty and joined no history"
    );
}

impl StreamAccumulator {
    /// Create a new accumulator in the initial state.
    ///
    /// Returns a fresh accumulator ready to receive
    /// [`StreamEvent`]s. Equivalent to [`default`](Self::default).
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::StreamAccumulator;
    ///
    /// let mut acc = StreamAccumulator::new();
    /// // acc.process(&event).unwrap();
    /// let message = acc.build();
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Process a single stream event and update internal state.
    ///
    /// Called for each [`StreamEvent`] as it arrives from the SSE
    /// connection. The accumulator keeps a [`Vec`] of in-progress parts
    /// so that providers which leave several parts open at once — OpenAI
    /// interleaves parallel tool calls — accumulate each one
    /// independently. Each [`PartStart`](StreamEvent::PartStart) opens a
    /// new slot keyed by its `index` and lane kind; each
    /// [`IndexedDelta`](StreamEvent::IndexedDelta) routes to the open slot
    /// matching both its index and its kind — text fragments only enter
    /// text slots, tool-argument fragments only enter tool slots, so a
    /// reused index across lanes cannot corrupt either; each
    /// [`PartStop`](StreamEvent::PartStop) closes the slot its `index`
    /// names, or the oldest open slot when the index is `None` (legacy
    /// FIFO, kept for third-party emitters and pre-index events).
    /// Providers that only ever hold one slot open (Anthropic, Gemini)
    /// behave exactly as on a single-slot accumulator.
    ///
    /// # Arguments
    ///
    /// - `event` — A reference to the [`StreamEvent`] to process.
    ///
    /// # Event Handling
    ///
    /// - [`MessageStart`](StreamEvent::MessageStart) — Captures the model name.
    /// - [`PartStart`](StreamEvent::PartStart) — Opens a new in-progress
    ///   slot for the given `index` (text or tool call, decided by the
    ///   carried part). Several slots may be open at once.
    /// - [`IndexedDelta`](StreamEvent::IndexedDelta) — Routes the
    ///   fragment to the open slot matching both its `index` and its kind
    ///   (text, tool, or thinking) and appends it to that slot's buffer.
    /// - [`PartStop`](StreamEvent::PartStop) — Flushes the slot its
    ///   `index` names (or the oldest still-open slot when the index is
    ///   `None`) into a finished [`MessagePart`] and drops it.
    /// - [`MessageDelta`](StreamEvent::MessageDelta) — Captures usage statistics.
    /// - [`MessageStop`](StreamEvent::MessageStop) / [`Ping`](StreamEvent::Ping) — Ignored.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::{StreamAccumulator, StreamEvent, MessageStart, MessageMetadata,
    ///     PartStart, IndexedDelta, DeltaPart};
    /// use loopctl::message::MessagePart;
    ///
    /// let mut acc = StreamAccumulator::new();
    /// let start = MessageStart {
    ///     message: MessageMetadata {
    ///         id: "msg_1".to_string(),
    ///         role: "assistant".to_string(),
    ///         model: "test".to_string(),
    ///     },
    /// };
    /// acc.process(&StreamEvent::MessageStart(start)).unwrap();
    /// acc.process(&StreamEvent::PartStart(PartStart { index: 0, part: Some(MessagePart::text("")) })).unwrap();
    /// let delta = IndexedDelta {
    ///     index: 0,
    ///     delta: DeltaPart::Text { text: "hi".to_string() },
    /// };
    /// acc.process(&StreamEvent::IndexedDelta(delta)).unwrap();
    /// acc.process(&StreamEvent::MessageStop).unwrap();
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`StreamError::InvalidToolInputJson`] if the accumulated
    /// tool-call JSON cannot be parsed when a [`PartStop`](StreamEvent::PartStop)
    /// event is processed.
    pub fn process(&mut self, event: &StreamEvent) -> Result<(), StreamError> {
        match event {
            StreamEvent::MessageStart(msg_start) => {
                self.model = Some(msg_start.message.model.clone());
                Ok(())
            }
            StreamEvent::PartStart(part_start) => {
                let kind = match &part_start.part {
                    Some(MessagePart::ToolCall { .. }) => OpenPartKind::Tool,
                    Some(MessagePart::ProviderEvent { .. }) => OpenPartKind::Event,
                    Some(_) => OpenPartKind::Text,
                    None => OpenPartKind::Thinking,
                };
                let mut slot = OpenPart {
                    index: part_start.index,
                    kind,
                    ..Default::default()
                };
                if let Some(MessagePart::ProviderEvent { .. }) = &part_start.part {
                    slot.whole.clone_from(&part_start.part);
                }
                if let Some(MessagePart::ToolCall {
                    id,
                    name,
                    signature,
                    ..
                }) = &part_start.part
                {
                    slot.tool_id.clone_from(id);
                    slot.tool_name.clone_from(name);
                    slot.tool_signature.clone_from(signature);
                }
                self.open.push(slot);
                Ok(())
            }
            StreamEvent::IndexedDelta(delta) => {
                let kind = match &delta.delta {
                    DeltaPart::InputJson { .. } | DeltaPart::ToolCall { .. } => OpenPartKind::Tool,
                    DeltaPart::Text { .. } => OpenPartKind::Text,
                    DeltaPart::Thinking { .. } => OpenPartKind::Thinking,
                };
                let Some(slot) = self
                    .open
                    .iter_mut()
                    .find(|s| s.kind == kind && s.index == delta.index)
                else {
                    return Ok(());
                };
                match &delta.delta {
                    DeltaPart::Text { text } => {
                        slot.text.push_str(text);
                    }
                    DeltaPart::InputJson { partial_json } => {
                        slot.tool_input.push_str(partial_json);
                    }
                    DeltaPart::ToolCall { partial_json } => {
                        if let Some(s) = partial_json.as_str() {
                            slot.tool_input.push_str(s);
                        }
                    }
                    DeltaPart::Thinking {
                        text,
                        signature,
                        redacted,
                    } => {
                        slot.thinking.push_str(text);
                        if signature.is_some() {
                            slot.thinking_signature.clone_from(signature);
                        }
                        if redacted.is_some() {
                            slot.thinking_redacted.clone_from(redacted);
                        }
                    }
                }
                Ok(())
            }
            StreamEvent::PartStop { index } => {
                let pos = match index {
                    Some(i) => self.open.iter().position(|s| s.index == *i),
                    None => (!self.open.is_empty()).then_some(0),
                };
                let Some(pos) = pos else {
                    return Ok(());
                };
                let slot = self.open.remove(pos);
                let flushed = match slot.kind {
                    OpenPartKind::Event => slot.whole,
                    OpenPartKind::Text if !slot.text.is_empty() => {
                        Some(MessagePart::text(slot.text))
                    }
                    OpenPartKind::Thinking
                        if !slot.thinking.is_empty()
                            || slot.thinking_signature.is_some()
                            || slot.thinking_redacted.is_some() =>
                    {
                        Some(MessagePart::Thinking {
                            text: slot.thinking,
                            signature: slot.thinking_signature,
                            redacted: slot.thinking_redacted,
                        })
                    }
                    OpenPartKind::Thinking => {
                        record_empty_thinking_lane();
                        None
                    }
                    OpenPartKind::Tool if !slot.tool_name.is_empty() => {
                        let input: Value = if slot.tool_input.is_empty() {
                            Value::Object(serde_json::Map::new())
                        } else {
                            serde_json::from_str(&slot.tool_input).map_err(|e| {
                                StreamError::InvalidToolInputJson(e, slot.tool_input.clone())
                            })?
                        };
                        Some(MessagePart::tool_call_with_signature(
                            slot.tool_id,
                            slot.tool_name,
                            input,
                            slot.tool_signature,
                        ))
                    }
                    _ => None,
                };
                if let Some(part) = flushed {
                    self.completed.push(part);
                }
                Ok(())
            }
            StreamEvent::MessageDelta(delta) => {
                self.usage = delta.usage;
                Ok(())
            }
            StreamEvent::MessageStop | StreamEvent::Ping => Ok(()),
        }
    }

    /// Returns a slice of the accumulated [`MessagePart`]s so far.
    ///
    /// Unlike [`build`](Self::build), this does not consume the
    /// accumulator. Useful for checking whether any content has been
    /// received before the stream times out.
    #[must_use]
    pub fn peek_parts(&self) -> &[MessagePart] {
        &self.completed
    }

    /// Consume the accumulator and produce the final [`Message`].
    ///
    /// Called after all [`StreamEvent`]s have been processed via
    /// [`process`](Self::process). Returns a [`Message`] with role
    /// [`Role::Assistant`](crate::message::Role::Assistant) and the
    /// accumulated [`MessagePart`]s.
    ///
    /// # Returns
    ///
    /// A complete [`Message`] assembled from all processed events.
    /// If no parts were received, the message will have
    /// an empty `content` vector.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::StreamAccumulator;
    /// use loopctl::message::Role;
    ///
    /// let acc = StreamAccumulator::new();
    /// let message = acc.build();
    /// assert_eq!(message.role, Role::Assistant);
    /// ```
    #[must_use]
    pub fn build(self) -> Message {
        Message {
            role: crate::message::Role::Assistant,
            parts: self.completed,
        }
    }

    /// Get the accumulated token usage, if available.
    ///
    /// Returns the [`Usage`] statistics captured from the
    /// [`MessageDelta`](StreamEvent::MessageDelta) event. Returns
    /// `None` if no `MessageDelta` event has been processed yet.
    /// Safe to call at any time — even before the stream completes.
    ///
    /// # Returns
    ///
    /// A reference to the [`Usage`] data, or `None` if unavailable.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::{StreamAccumulator, Usage};
    ///
    /// let mut acc = StreamAccumulator::new();
    /// if let Some(usage) = acc.usage() {
    ///     let _total = usage.total_tokens();
    /// }
    /// ```
    #[must_use]
    pub fn usage(&self) -> Option<&Usage> {
        self.usage.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_serialized_usage_deserializes() {
        let two_field: Usage =
            serde_json::from_str(r#"{"input_tokens":3,"output_tokens":5}"#).expect("usage json");
        assert_eq!((two_field.input_tokens, two_field.output_tokens), (3, 5));
        assert_eq!(two_field.cached_input_tokens, 0);
        assert_eq!(
            (two_field.cache_write_tokens, two_field.reasoning_tokens),
            (0, 0),
            "a pre-detail usage blob deserializes with unreported detail"
        );

        let cached_era: Usage =
            serde_json::from_str(r#"{"input_tokens":9,"output_tokens":2,"cached_input_tokens":7}"#)
                .expect("cached-era usage json");
        assert_eq!(cached_era.cached_input_tokens, 7);
        assert_eq!(
            (cached_era.cache_write_tokens, cached_era.reasoning_tokens),
            (0, 0),
            "a blob carrying only the cached share reads the newer detail fields as unreported"
        );
    }

    #[test]
    fn test_stream_stop_reason_from_api_str() {
        assert_eq!(
            StreamStopReason::from_api_str("tool_call"),
            Some(StreamStopReason::ToolCall)
        );
        assert_eq!(
            StreamStopReason::from_api_str("tool_use"),
            Some(StreamStopReason::ToolCall)
        );
        assert_eq!(
            StreamStopReason::from_api_str("max_tokens"),
            Some(StreamStopReason::MaxTokens)
        );
        assert_eq!(
            StreamStopReason::from_api_str("end_turn"),
            Some(StreamStopReason::EndTurn)
        );
        assert_eq!(
            StreamStopReason::from_api_str("stop_sequence"),
            Some(StreamStopReason::StopSequence)
        );
        assert_eq!(StreamStopReason::from_api_str("unknown"), None);
    }

    #[test]
    fn test_stream_stop_reason_to_api_str() {
        assert_eq!(StreamStopReason::ToolCall.to_api_str(), "tool_call");
        assert_eq!(StreamStopReason::MaxTokens.to_api_str(), "max_tokens");
        assert_eq!(StreamStopReason::EndTurn.to_api_str(), "end_turn");
        assert_eq!(StreamStopReason::StopSequence.to_api_str(), "stop_sequence");
    }

    #[test]
    fn test_stream_stop_reason_should_continue() {
        assert!(StreamStopReason::ToolCall.should_continue_tool_loop());
        assert!(!StreamStopReason::EndTurn.should_continue_tool_loop());
        assert!(!StreamStopReason::MaxTokens.should_continue_tool_loop());
    }

    #[test]
    fn test_usage() {
        let usage = Usage::new(100, 50);
        assert_eq!(usage.input_tokens, 100);
        assert_eq!(usage.output_tokens, 50);
        assert_eq!(usage.total_tokens(), 150);
    }

    #[test]
    fn test_usage_default() {
        let usage = Usage::default();
        assert_eq!(usage.total_tokens(), 0);
    }

    #[test]
    fn test_accumulator_text_message() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::MessageStart(MessageStart {
            message: MessageMetadata {
                id: "msg_1".to_string(),
                role: "assistant".to_string(),
                model: "test-model".to_string(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(crate::message::MessagePart::text("")),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Text {
                text: "Hello".to_string(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Text {
                text: " world".to_string(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();
        acc.process(&StreamEvent::MessageDelta(MessageDelta {
            delta: MessageDeltaPayload {
                stop_reason: Some("end_turn".to_string()),
            },
            usage: Some(Usage::new(10, 5)),
        }))
        .unwrap();
        acc.process(&StreamEvent::MessageStop).unwrap();

        let msg = acc.build();
        assert_eq!(msg.role, crate::message::Role::Assistant);
        assert_eq!(msg.parts.len(), 1);
        assert_eq!(msg.parts[0].as_text(), Some("Hello world"));
    }

    proptest::proptest! {
        /// The thinking slot's merge laws, for any delta order: text is
        /// append-only in arrival order, and the signature/redacted
        /// payloads equal the last `Some` delivered (or `None` when none
        /// was). The overwrite is the law — pinned as such, so a change
        /// to either law reddens this property, not a user's run.
        #[test]
        fn generated_thinking_delta_orders_hold_the_merge_laws(
            deltas in proptest::collection::vec(
                (proptest::option::of(proptest::string::string_regex("[a-c]{1,3}").unwrap()),
                 proptest::option::of(proptest::string::string_regex("[xy]{1,2}").unwrap()),
                 proptest::option::of(proptest::string::string_regex("[mn]{1,2}").unwrap())),
                1..=12
            ),
        ) {
            let mut acc = StreamAccumulator::new();
            acc.process(&StreamEvent::PartStart(PartStart {
                index: 1,
                part: None,
            }))
            .unwrap();
            let mut expected_text = String::new();
            let mut expected_signature: Option<String> = None;
            let mut expected_redacted: Option<String> = None;
            for (text, signature, redacted) in &deltas {
                acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
                    index: 1,
                    delta: DeltaPart::Thinking {
                        text: text.clone().unwrap_or_default(),
                        signature: signature.clone(),
                        redacted: redacted.clone(),
                    },
                }))
                .unwrap();
                expected_text.push_str(text.as_deref().unwrap_or(""));
                if let Some(sig) = signature {
                    expected_signature = Some(sig.clone());
                }
                if let Some(payload) = redacted {
                    expected_redacted = Some(payload.clone());
                }
            }
            acc.process(&StreamEvent::PartStop { index: Some(1) })
                .unwrap();
            let built = acc.build();
            let anything_accumulated = !expected_text.is_empty()
                || expected_signature.is_some()
                || expected_redacted.is_some();
            if anything_accumulated {
                match built.parts.first().expect("a fed slot flushes on close") {
                    crate::message::MessagePart::Thinking { text, signature, redacted } => {
                        proptest::prop_assert_eq!(text, &expected_text);
                        proptest::prop_assert_eq!(signature, &expected_signature);
                        proptest::prop_assert_eq!(redacted, &expected_redacted);
                    }
                    other => {
                        proptest::prop_assert!(false, "expected a Thinking part, got {other:?}");
                    }
                }
            } else {
                proptest::prop_assert!(
                    built.parts.is_empty(),
                    "an all-empty delta sequence is an empty lane — nothing builds"
                );
            }
        }
    }

    #[test]
    fn test_accumulator_tool_call() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::tool_call(
                "tool_1",
                "read_file",
                Value::Object(serde_json::Map::new()),
            )),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::InputJson {
                partial_json: r#"{"path":"/tmp/test"}"#.to_string(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 1);
        assert!(msg.parts[0].is_tool_call());
    }

    #[test]
    fn test_accumulator_interleaved_tool_calls() {
        // Reproduces OpenAI's parallel-tool-call wire shape: two tool
        // calls opened up front, argument fragments interleaved across
        // their indices, both closed by bare PartStops at the end.
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::tool_call(
                "call_a",
                "echo",
                Value::Object(serde_json::Map::new()),
            )),
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 1,
            part: Some(MessagePart::tool_call(
                "call_b",
                "search",
                Value::Object(serde_json::Map::new()),
            )),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::InputJson {
                partial_json: r#"{"msg":"#.to_string(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 1,
            delta: DeltaPart::InputJson {
                partial_json: r#"{"q":"#.to_string(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::InputJson {
                partial_json: r#""a"}"#.to_string(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 1,
            delta: DeltaPart::InputJson {
                partial_json: r#""b"}"#.to_string(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 2);
        match &msg.parts[0] {
            MessagePart::ToolCall { name, input, .. } => {
                assert_eq!(name, "echo");
                assert_eq!(input, &serde_json::json!({"msg": "a"}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
        match &msg.parts[1] {
            MessagePart::ToolCall { name, input, .. } => {
                assert_eq!(name, "search");
                assert_eq!(input, &serde_json::json!({"q": "b"}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn test_accumulator_empty() {
        let acc = StreamAccumulator::new();
        let msg = acc.build();
        assert_eq!(msg.parts.len(), 0);
    }

    #[test]
    fn test_accumulator_usage() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::MessageDelta(MessageDelta {
            delta: MessageDeltaPayload { stop_reason: None },
            usage: Some(Usage::new(100, 50)),
        }))
        .unwrap();
        assert_eq!(acc.usage().unwrap().total_tokens(), 150);
    }

    #[test]
    fn test_stream_event_variants() {
        let _ = StreamEvent::Ping;
        let _ = StreamEvent::MessageStop;
        let _ = StreamEvent::PartStop { index: None };
    }

    #[test]
    fn test_accumulator_invalid_tool_json() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::tool_call(
                "tool_1",
                "bad_tool",
                Value::Object(serde_json::Map::new()),
            )),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::InputJson {
                partial_json: "not valid json{".to_string(),
            },
        }))
        .unwrap();

        let result = acc.process(&StreamEvent::PartStop { index: None });
        assert!(result.is_err());
        let err = result.unwrap_err();
        match &err {
            StreamError::InvalidToolInputJson(_, raw) => {
                assert_eq!(raw, "not valid json{");
            }
        }
    }

    #[test]
    fn test_accumulator_tool_call_empty_input() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::tool_call(
                "tool_1",
                "no_args",
                Value::Object(serde_json::Map::new()),
            )),
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 1);
        assert!(msg.parts[0].is_tool_call());
    }

    #[test]
    fn test_accumulator_ignores_delta_with_mismatched_index() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::text("")),
        }))
        .unwrap();

        // Delta arrives with index 1 — mismatch! Must NOT panic, must be ignored.
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 1,
            delta: DeltaPart::Text {
                text: "ignored".into(),
            },
        }))
        .unwrap();

        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Text {
                text: "hello".into(),
            },
        }))
        .unwrap();

        acc.process(&StreamEvent::PartStop { index: None }).unwrap();

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 1);
        assert_eq!(msg.parts[0].as_text(), Some("hello"));
    }

    #[test]
    fn test_accumulator_ignores_input_json_with_mismatched_index() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::text("")),
        }))
        .unwrap();

        // InputJson delta at wrong index — should be ignored.
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 5,
            delta: DeltaPart::InputJson {
                partial_json: "{\"bad\":true}".into(),
            },
        }))
        .unwrap();

        acc.process(&StreamEvent::PartStop { index: None }).unwrap();

        let msg = acc.build();
        assert!(msg.parts.is_empty());
    }

    #[test]
    fn test_accumulator_delta_tool_call_string_value() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::tool_call("id1", "search", Value::Null)),
        }))
        .unwrap();

        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::ToolCall {
                partial_json: Value::String("{\"q\":\"rust\"}".into()),
            },
        }))
        .unwrap();

        acc.process(&StreamEvent::PartStop { index: None }).unwrap();

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 1);
        if let MessagePart::ToolCall { input, .. } = &msg.parts[0] {
            assert_eq!(input["q"], "rust");
        } else {
            panic!("expected ToolCall");
        }
    }

    #[test]
    fn test_accumulator_delta_tool_call_non_string_ignored() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::tool_call("id1", "search", Value::Null)),
        }))
        .unwrap();

        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::ToolCall {
                partial_json: Value::Number(42.into()),
            },
        }))
        .unwrap();

        acc.process(&StreamEvent::PartStop { index: None }).unwrap();

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 1);
        if let MessagePart::ToolCall { input, .. } = &msg.parts[0] {
            assert!(input.is_object());
        }
    }

    #[test]
    fn test_accumulator_ping_no_op() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::Ping).unwrap();
        assert!(acc.usage().is_none());
        let msg = acc.build();
        assert!(msg.parts.is_empty());
    }

    #[test]
    fn test_accumulator_message_stop_no_op() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::text("")),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Text { text: "hi".into() },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();
        acc.process(&StreamEvent::MessageStop).unwrap();

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 1);
        assert_eq!(msg.parts[0].as_text(), Some("hi"));
    }

    #[test]
    fn test_accumulator_multiple_text_parts() {
        let mut acc = StreamAccumulator::new();

        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::text("")),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Text {
                text: "hello".into(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();

        acc.process(&StreamEvent::PartStart(PartStart {
            index: 1,
            part: Some(MessagePart::text("")),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 1,
            delta: DeltaPart::Text {
                text: "world".into(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 2);
        assert_eq!(msg.parts[0].as_text(), Some("hello"));
        assert_eq!(msg.parts[1].as_text(), Some("world"));
    }

    #[test]
    fn test_accumulator_message_delta_overwrites_usage() {
        let mut acc = StreamAccumulator::new();

        acc.process(&StreamEvent::MessageDelta(MessageDelta {
            delta: MessageDeltaPayload {
                stop_reason: Some("end_turn".into()),
            },
            usage: Some(Usage::new(100, 50)),
        }))
        .unwrap();
        assert_eq!(acc.usage().unwrap().input_tokens, 100);
        assert_eq!(acc.usage().unwrap().output_tokens, 50);

        acc.process(&StreamEvent::MessageDelta(MessageDelta {
            delta: MessageDeltaPayload {
                stop_reason: Some("max_tokens".into()),
            },
            usage: Some(Usage::new(200, 75)),
        }))
        .unwrap();
        assert_eq!(acc.usage().unwrap().input_tokens, 200);
        assert_eq!(acc.usage().unwrap().output_tokens, 75);
    }

    #[test]
    fn thinking_flushes_as_its_own_part_not_into_text() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 1,
            part: None,
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 1,
            delta: DeltaPart::Thinking {
                text: "reasoning here".into(),
                signature: None,
                redacted: None,
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();
        let msg = acc.build();
        let text = msg.parts.iter().find_map(|p| match p {
            MessagePart::Text { text } => Some(text.as_str()),
            _ => None,
        });
        assert!(
            !text.unwrap_or("").contains("reasoning here"),
            "reasoning must not leak into the message text: {text:?}"
        );
        let thinking = msg.parts.iter().find_map(|p| match p {
            MessagePart::Thinking { text, .. } => Some(text.as_str()),
            _ => None,
        });
        assert_eq!(
            thinking,
            Some("reasoning here"),
            "a non-empty thinking lane flushes as its own part: {:?}",
            msg.parts
        );
    }

    #[test]
    fn signature_and_redacted_payload_survive_into_the_built_message() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: None,
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Thinking {
                text: "visible reasoning".into(),
                signature: Some("sig-blob".into()),
                redacted: None,
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: Some(0) })
            .unwrap();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 1,
            part: None,
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 1,
            delta: DeltaPart::Thinking {
                text: String::new(),
                signature: None,
                redacted: Some("opaque-data".into()),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: Some(1) })
            .unwrap();
        let msg = acc.build();
        assert_eq!(
            msg.parts.len(),
            2,
            "both thinking lanes flush: {:?}",
            msg.parts
        );
        assert!(
            matches!(
                msg.parts.first(),
                Some(MessagePart::Thinking { text, signature, redacted })
                    if text == "visible reasoning"
                        && signature.as_deref() == Some("sig-blob")
                        && redacted.is_none()
            ),
            "the signature latches onto the signed thinking part: {:?}",
            msg.parts
        );
        assert!(
            matches!(
                msg.parts.get(1),
                Some(MessagePart::Thinking { text, signature, redacted })
                    if text.is_empty()
                        && signature.is_none()
                        && redacted.as_deref() == Some("opaque-data")
            ),
            "a redacted lane flushes on its payload alone: {:?}",
            msg.parts
        );
    }

    #[test]
    fn a_text_fragment_after_the_signature_keeps_the_latched_signature() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: None,
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Thinking {
                text: "visible reasoning".into(),
                signature: Some("sig-blob".into()),
                redacted: None,
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Thinking {
                text: " continued".into(),
                signature: None,
                redacted: None,
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: Some(0) })
            .unwrap();
        let msg = acc.build();
        assert!(
            matches!(
                msg.parts.first(),
                Some(MessagePart::Thinking { text, signature, redacted })
                    if text == "visible reasoning continued"
                        && signature.as_deref() == Some("sig-blob")
                        && redacted.is_none()
            ),
            "a later text fragment must not erase the latched signature: {:?}",
            msg.parts
        );
    }

    #[test]
    fn input_json_never_enters_text_slot() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::text("")),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Text {
                text: "answer".into(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::InputJson {
                partial_json: r#"{"msg":"hi"}"#.into(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: Some(0) })
            .unwrap();
        let msg = acc.build();
        assert_eq!(
            msg.parts.len(),
            1,
            "tool-argument deltas must not open or flush extra parts"
        );
        match &msg.parts[0] {
            MessagePart::Text { text } => assert_eq!(text, "answer"),
            other => panic!("expected Text, got {other:?}"),
        }
    }

    #[test]
    fn addressed_part_stop_closes_named_slot() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::tool_call("call_a", "echo", Value::Null)),
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 1,
            part: Some(MessagePart::tool_call("call_b", "search", Value::Null)),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 1,
            delta: DeltaPart::InputJson {
                partial_json: r#"{"q":"rust"}"#.into(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: Some(1) })
            .unwrap();
        let msg = acc.build();
        assert_eq!(
            msg.parts.len(),
            1,
            "the named slot flushes; the still-open slot does not"
        );
        match &msg.parts[0] {
            MessagePart::ToolCall { id, input, .. } => {
                assert_eq!(id, "call_b");
                assert_eq!(input, &serde_json::json!({"q": "rust"}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn part_stop_without_index_keeps_fifo() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 3,
            part: Some(MessagePart::tool_call("call_a", "echo", Value::Null)),
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::text("")),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Text { text: "hi".into() },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();
        acc.process(&StreamEvent::PartStop { index: None }).unwrap();
        let msg = acc.build();
        assert_eq!(
            msg.parts.len(),
            2,
            "both slots flush in open order, not index order"
        );
        match &msg.parts[0] {
            MessagePart::ToolCall { id, .. } => assert_eq!(
                id, "call_a",
                "the first-opened slot closes first regardless of its index"
            ),
            other => panic!("expected ToolCall, got {other:?}"),
        }
        match &msg.parts[1] {
            MessagePart::Text { text } => assert_eq!(text, "hi"),
            other => panic!("expected Text, got {other:?}"),
        }
    }

    #[test]
    fn part_stop_deserializes_without_index_for_back_compat() {
        let legacy: StreamEvent = serde_json::from_str(r#"{"type":"part_stop"}"#)
            .expect("events serialized before the index existed must still load");
        assert!(
            matches!(legacy, StreamEvent::PartStop { index: None }),
            "a missing index deserializes as the legacy FIFO close"
        );
        let addressed: StreamEvent = serde_json::from_str(r#"{"type":"part_stop","index":2}"#)
            .expect("the addressed form must load");
        assert!(matches!(
            addressed,
            StreamEvent::PartStop { index: Some(2) }
        ));
        let round: StreamEvent =
            serde_json::from_str(&serde_json::to_string(&addressed).unwrap()).unwrap();
        assert!(
            matches!(round, StreamEvent::PartStop { index: Some(2) }),
            "the addressed form must survive a serialize/deserialize round trip"
        );
    }

    #[test]
    fn addressed_part_stop_for_unknown_index_is_a_noop() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::text("")),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Text { text: "hi".into() },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: Some(7) })
            .unwrap();
        let msg = acc.build();
        assert!(
            msg.parts.is_empty(),
            "a stop naming no open slot closes nothing; the still-open slot drops at build"
        );
    }

    #[test]
    fn addressed_stop_closes_oldest_slot_at_shared_index() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 1,
            part: None,
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 1,
            part: Some(MessagePart::tool_call("call_b", "search", Value::Null)),
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: Some(1) })
            .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 1,
            delta: DeltaPart::InputJson {
                partial_json: r#"{"q":"rust"}"#.into(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: Some(1) })
            .unwrap();
        let msg = acc.build();
        assert_eq!(
            msg.parts.len(),
            1,
            "the first close hits the older thinking slot; the tool slot stays open for its deltas"
        );
        match &msg.parts[0] {
            MessagePart::ToolCall { input, .. } => assert_eq!(
                input,
                &serde_json::json!({"q": "rust"}),
                "arguments arriving after the shared-index close must still land in the tool slot"
            ),
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn text_delta_never_enters_tool_slot() {
        let mut acc = StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::tool_call("call_1", "echo", Value::Null)),
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Text {
                text: "stray narration".into(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::InputJson {
                partial_json: r#"{"msg":"hi"}"#.into(),
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::PartStop { index: Some(0) })
            .unwrap();
        let msg = acc.build();
        assert_eq!(
            msg.parts.len(),
            1,
            "a text delta must not open or flush an extra part in a tool lane"
        );
        match &msg.parts[0] {
            MessagePart::ToolCall { input, .. } => assert_eq!(
                input,
                &serde_json::json!({"msg": "hi"}),
                "the tool arguments must be untouched by the stray text delta"
            ),
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn deltapart_thinking_serde_roundtrip() {
        let delta = DeltaPart::Thinking {
            text: "hmm".into(),
            signature: None,
            redacted: None,
        };
        let json = serde_json::to_string(&delta).unwrap();
        assert_eq!(json, r#"{"type":"thinking_delta","text":"hmm"}"#);
        let parsed: DeltaPart = serde_json::from_str(&json).unwrap();
        match &parsed {
            DeltaPart::Thinking { text, .. } => assert_eq!(text, "hmm"),
            other => panic!("expected Thinking, got {other:?}"),
        }
    }

    #[test]
    fn deltapart_thinking_empty_text_roundtrip() {
        let delta = DeltaPart::Thinking {
            text: String::new(),
            signature: None,
            redacted: None,
        };
        let json = serde_json::to_string(&delta).unwrap();
        let parsed: DeltaPart = serde_json::from_str(&json).unwrap();
        match &parsed {
            DeltaPart::Thinking { text, .. } => assert_eq!(text, ""),
            other => panic!("expected Thinking with empty text, got {other:?}"),
        }
    }

    #[test]
    fn deltapart_thinking_match_compiles() {
        let delta = DeltaPart::Thinking {
            text: "x".into(),
            signature: None,
            redacted: None,
        };
        let result = match &delta {
            DeltaPart::Text { text } => format!("text:{text}"),
            DeltaPart::Thinking { text, .. } => format!("thinking:{text}"),
            DeltaPart::ToolCall { .. } | DeltaPart::InputJson { .. } => "other".into(),
        };
        assert_eq!(result, "thinking:x");
    }

    #[test]
    fn a_paused_turn_stop_reason_round_trips_through_serde() {
        let json = serde_json::to_string(&StreamStopReason::PauseTurn).expect("serializes");
        assert_eq!(
            json, r#""PauseTurn""#,
            "the variant's name is its wire form, like its siblings"
        );
        let back: StreamStopReason = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back, StreamStopReason::PauseTurn);
        assert!(
            !back.should_continue_tool_loop(),
            "a paused turn is not a tool call: nothing is dispatched for it"
        );
    }
}
