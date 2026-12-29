//! Message types for agent conversations.
//!
//! Core message representation used throughout the loopctl framework for communication between users, agents, and
//! tools. Messages consist of a [`Role`] and a list of [`MessagePart`]s,
//! supporting plain text, base64-encoded images, PDF documents, tool
//! invocations, and tool results.
//!
//! Messages flow through the system in a conversation history — a
//! `Vec<Message>` that is sent to the LLM API on each turn and appended
//! to as the conversation progresses. The API produces assistant messages
//! (potentially with tool-call parts), and the framework responds with
//! user-role messages containing tool results.
//!
//! # Provided Types
//!
//! - **[`Message`]** — A single message in a conversation, with a [`Role`]
//!   and zero or more [`MessagePart`]s.
//! - **[`Role`]** — Who sent the message (`User` or `Assistant`).
//! - **[`MessagePart`]** — A polymorphic part (text, image, document, tool-call, or tool-result).
//! - **[`ImageSource`]** — Base64-encoded image data in loopctl API format.
//! - **[`DocumentSource`]** / **[`DocumentMediaType`]** — A document part's base64 bytes and format (PDF).
//! - **[`ToolContent`]** — Content returned by a tool (string or multipart).
//! - **[`ToolContentPart`]** — A single part of a multipart tool result.
//!
//! # Message Flow
//!
//! A turn starts with a user message (`Message::user`), which is sent to the
//! LLM API. The API responds with an assistant message that may contain plain
//! text plus one or more `MessagePart::ToolCall` parts. For each tool call,
//! the framework executes the tool and appends a user-role message carrying a
//! `MessagePart::ToolResult` part back into the history. The API then
//! continues, typically producing a final assistant text message that
//! completes the turn.
//!
//! # Quick Start
//!
//! ```rust
//! use loopctl::message::{Message, MessagePart, Role, ToolContent};
//!
//! // Create a simple user message
//! let user_msg = Message::user("What files are in /tmp?");
//!
//! // Create an assistant message with a tool invocation
//! let assistant_msg = Message::new(
//!     Role::Assistant,
//!     vec![
//!         MessagePart::text("Let me check that for you."),
//!         MessagePart::tool_call("tool_1", "list_files", serde_json::json!({"path": "/tmp"})),
//!     ],
//! );
//!
//! // Create a tool-result message
//! let tool_result_msg = Message::new(
//!     Role::User, // tool results are sent back as "user" role
//!     vec![
//!         MessagePart::tool_result("tool_1", "list_files", ToolContent::from_string("file1.txt\nfile2.txt"), false),
//!     ],
//! );
//! ```

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

/// A message in the conversation.
///
/// Messages are the fundamental unit of communication between users,
/// agents, and tools. Each message has a [`Role`] and a list of
/// [`MessagePart`]s. The `parts` is a `Vec<MessagePart>` because
/// a single assistant response can contain both text and tool-call
/// parts.
///
/// # Construction
///
/// Use the [`user`](Message::user) and [`assistant`](Message::assistant)
/// convenience constructors for simple text messages, or [`new`](Message::new)
/// for messages with multiple parts.
///
/// # Example
///
/// ```rust
/// use loopctl::message::{Message, Role};
/// let msg = Message::user("Hello, agent!");
/// assert_eq!(msg.role, Role::User);
/// assert_eq!(msg.parts.len(), 1);
/// ```
/// `#[non_exhaustive]` so fields can be added in minor
/// releases — construct through [`new`](Self::new) or the
/// `Message::user`-style helpers; struct literals compile
/// only inside the crate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Message {
    /// Who sent this message.
    ///
    /// Determines whether the message came from the [`User`](Role::User)
    /// or the [`Assistant`](Role::Assistant). Tool-result messages are
    /// typically sent with [`Role::User`] per convention.
    pub role: Role,

    /// The parts in this message.
    ///
    /// A message can contain multiple parts of different types — for
    /// example, an assistant response might include a [`Text`](MessagePart::Text)
    /// part followed by a [`ToolCall`](MessagePart::ToolCall) block.
    /// An empty vector is valid and represents a message with no content.
    pub parts: Vec<MessagePart>,
}

/// Fold runs of adjacent assistant messages into one message.
///
/// The compaction seam's coalescer and the Anthropic request build's
/// safety net: some providers (zai's GLM among them) reject two
/// adjacent assistant messages outright, and a compaction summary
/// placed at the head of a preserved tail that opens with an
/// assistant turn produces exactly that shape. The run folds into
/// one assistant message carrying the parts of every member in
/// order — the summary's parts first, then the tail's — the same
/// glued shape a transcript rebuild produces. Runs of user or system
/// messages pass through untouched.
///
/// The machine seam covers every compactor's output; the
/// provider-side safety net lives in the Anthropic request build
/// alone (which zai rides) — the other providers tolerate the
/// adjacent-assistant shape today, and a transcript rebuild
/// coalesces before resuming, so the guarantee is universal in
/// practice but the *wire* merge is Anthropic-build-only until a
/// strict consumer appears on another route.
/// Guarantee a tool-carrying assistant never opens a request.
///
/// Some providers reject a request whose first message is an
/// assistant carrying a tool call — the shape a compacted history can
/// wear when its head coalesces the summary into the tail's opening
/// tool turn. When `messages` opens that way, a minimal user message
/// rides ahead of it so the request opens the way providers expect;
/// every other shape passes through untouched. A per-request,
/// stateless repair: the injected head is never persisted, so a
/// compactor that keeps producing the shape cannot lock the engine
/// into an inject-and-drop loop.
#[cfg(feature = "anthropic")]
pub(crate) fn user_head_before_tool_use_opening(messages: Vec<Message>) -> Vec<Message> {
    let opens_with_tool_use = messages.first().is_some_and(|first| {
        first.role == Role::Assistant
            && first
                .parts
                .iter()
                .any(|part| matches!(part, MessagePart::ToolCall { .. }))
    });
    if opens_with_tool_use {
        let mut out = Vec::with_capacity(messages.len().saturating_add(1));
        out.push(Message::user("(the conversation continues)"));
        out.extend(messages);
        out
    } else {
        messages
    }
}

pub(crate) fn coalesce_adjacent_assistants(messages: Vec<Message>) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::with_capacity(messages.len());
    for message in messages {
        if message.role == Role::Assistant
            && out.last().is_some_and(|prev| prev.role == Role::Assistant)
        {
            if let Some(previous) = out.last_mut() {
                let previous_ends_text = previous
                    .parts
                    .last()
                    .is_some_and(crate::message::MessagePart::is_text);
                let next_starts_text = message
                    .parts
                    .first()
                    .is_some_and(crate::message::MessagePart::is_text);
                if previous_ends_text && next_starts_text {
                    previous
                        .parts
                        .push(crate::message::MessagePart::text("\n\n"));
                }
                previous.parts.extend(message.parts);
            }
        } else {
            out.push(message);
        }
    }
    out
}

impl Message {
    /// Create a user message from plain text.
    ///
    /// Convenience constructor that wraps the text in a single
    /// [`MessagePart::Text`] part with [`Role::User`].
    ///
    /// # Arguments
    ///
    /// - `text` — The message text. Accepts any type that implements
    ///   `Into<String>` (e.g. `&str`, `String`).
    ///
    /// # Returns
    ///
    /// A [`Message`] with role [`Role::User`] and one text part.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{Message, Role};
    /// let msg = Message::user("What is the weather today?");
    /// assert_eq!(msg.role, Role::User);
    /// ```
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            parts: vec![MessagePart::text(text)],
        }
    }

    /// Create an assistant message from plain text.
    ///
    /// Convenience constructor that wraps the text in a single
    /// [`MessagePart::Text`] part with [`Role::Assistant`].
    ///
    /// # Arguments
    ///
    /// - `text` — The message text. Accepts any type that implements
    ///   `Into<String>` (e.g. `&str`, `String`).
    ///
    /// # Returns
    ///
    /// A [`Message`] with role [`Role::Assistant`] and one text part.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{Message, Role};
    /// let msg = Message::assistant("The weather is sunny.");
    /// assert_eq!(msg.role, Role::Assistant);
    /// ```
    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            parts: vec![MessagePart::text(text)],
        }
    }

    /// Create a message with the given role and parts.
    ///
    /// Use this constructor when you need multiple parts
    /// (e.g. text + tool-call in the same message).
    ///
    /// # Arguments
    ///
    /// - `role` — The [`Role`] of the message sender.
    /// - `parts` — A vector of [`MessagePart`]s.
    ///
    /// # Returns
    ///
    /// A [`Message`] with the specified role and content.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{Message, MessagePart, Role};
    /// let msg = Message::new(Role::Assistant, vec![
    ///     MessagePart::text("Let me look that up."),
    ///     MessagePart::tool_call("t1", "search", serde_json::json!({"q": "weather"})),
    /// ]);
    /// ```
    #[must_use]
    pub const fn new(role: Role, parts: Vec<MessagePart>) -> Self {
        Self { role, parts }
    }

    /// Concatenate every text part into a single string.
    ///
    /// Walks the message's parts in order and joins all text content,
    /// skipping non-text parts (tool calls, tool results, images).
    #[must_use]
    pub fn text_content(&self) -> String {
        self.parts
            .iter()
            .filter_map(MessagePart::as_text)
            .collect::<Vec<_>>()
            .join("")
    }

    /// Collect the tool calls this message requests, in order.
    ///
    /// Scans the message's parts for tool-call parts and maps each to a
    /// `(id, name, input)` tuple. Returns an empty vector when the message
    /// contains no tool calls.
    ///
    /// The tuple deliberately carries dispatch bookkeeping only — it
    /// cannot carry the part's [`signature`](MessagePart::ToolCall.signature),
    /// so a caller rebuilding assistant parts from this view would drop
    /// the reasoning continuity token. Every in-crate consumer reads it
    /// for correlation alone and moves whole [`Message`] objects through
    /// history; keep it that way, or extend the view before rebuilding.
    #[must_use]
    pub fn tool_call_parts(&self) -> Vec<(&str, &str, &serde_json::Value)> {
        self.parts
            .iter()
            .filter_map(|part| match part {
                MessagePart::ToolCall {
                    id, name, input, ..
                } => Some((id.as_str(), name.as_str(), input)),
                _ => None,
            })
            .collect()
    }
}

/// The bytes that `data` decodes to, as a floor.
///
/// Four base64 characters carry three bytes, `=` padding carries none, and
/// a final short group counts only in whole bytes; whitespace and any other
/// character outside the alphabet count nothing. Every step is `checked`,
/// so a hostile length answers `None` instead of overflowing.
fn base64_decoded_len(data: &str) -> Option<u64> {
    let is_data = |c: char| c.is_ascii_alphanumeric() || matches!(c, '+' | '/');
    let chars = u64::try_from(data.chars().filter(|c| is_data(*c)).count()).ok()?;
    chars.checked_mul(3)?.checked_div(4)
}

/// A byte count for a reader: `768 B`, `1 KiB`, `1.5 MiB`.
///
/// The unit is chosen by the count — bytes under a kibibyte, kibibytes
/// under a mebibyte, mebibytes above — with a decimal shown only when the
/// count is not whole in that unit, and never more than one.
fn format_size(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    if bytes < KIB {
        return format!("{bytes} B");
    }
    let (whole, tenths, unit) = if bytes < MIB {
        (bytes / KIB, (bytes % KIB).saturating_mul(10) / KIB, "KiB")
    } else {
        (bytes / MIB, (bytes % MIB).saturating_mul(10) / MIB, "MiB")
    };
    if tenths == 0 {
        format!("{whole} {unit}")
    } else {
        format!("{whole}.{tenths} {unit}")
    }
}

impl fmt::Display for Message {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut chunks = Vec::new();
        for part in &self.parts {
            match part {
                MessagePart::Text { text } => {
                    chunks.push(text.clone());
                }
                MessagePart::Thinking { .. } => {}
                MessagePart::ToolCall { name, input, .. } => {
                    if let Ok(input_str) = serde_json::to_string(input) {
                        chunks.push(format!("[Tool: {name} with input: {input_str}]"));
                    }
                }
                MessagePart::ToolResult { output, .. } => {
                    chunks.push(format!("[Tool Result: {output}]"));
                }
                MessagePart::Image { source } => {
                    chunks.push(format!("[Image: {}]", source.media_type));
                }
                MessagePart::Document {
                    title,
                    media_type,
                    source,
                } => {
                    let name = title.as_deref().unwrap_or("untitled");
                    let size = match base64_decoded_len(&source.data) {
                        Some(bytes) => format_size(bytes),
                        None => "unknown size".to_string(),
                    };
                    chunks.push(format!(
                        "[document {name} ({}, {size})]",
                        media_type.as_mime()
                    ));
                }
                MessagePart::ProviderEvent { provider, kind, .. } => {
                    chunks.push(format!("[Provider event: {provider} {kind}]"));
                }
            }
        }
        write!(f, "{}", chunks.join("\n"))
    }
}

/// The role of a message sender in the conversation.
///
/// Each [`Message`] has exactly one role that identifies who produced
/// the content. Common LLM APIs use `"user"` for human messages and
/// tool results, and `"assistant"` for model responses.
///
/// # Serialization
///
/// Serialized as lowercase `snake_case` strings (`"user"`, `"assistant"`,
/// `"system"`) to match the API convention.
///
/// # Example
///
/// ```rust
/// use loopctl::message::{Role};
/// assert_eq!(Role::User.to_string(), "user");
/// assert_eq!(Role::Assistant.to_string(), "assistant");
/// assert_eq!(Role::System.to_string(), "system");
/// ```
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// A message from the human user.
    ///
    /// Also used for tool-result messages sent back to the API,
    /// per convention.
    User,

    /// A message from the assistant / LLM model.
    ///
    /// Contains the model's generated response, which may include
    /// text, tool-call invocations, or both.
    Assistant,

    /// Framework-injected context, such as a turn-boundary reminder.
    ///
    /// Providers map this to their native system representation: an inline
    /// `{role: "system"}` message on OpenAI, or the top-level system field on
    /// Anthropic and Gemini (which do not accept an inline system role
    /// mid-conversation). Application code does not normally construct
    /// `System` messages directly — they are produced by framework machinery
    /// like [`ContextContributor`](crate::contributor::ContextContributor).
    System,
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::User => write!(f, "user"),
            Self::Assistant => write!(f, "assistant"),
            Self::System => write!(f, "system"),
        }
    }
}

/// A part of message content within a [`Message`].
///
/// Messages can contain multiple types of content interleaved in a
/// single response: plain text, base64-encoded images, PDF documents,
/// tool-call invocations by the assistant, and tool results. Each variant
/// corresponds to a possible part type with tagged JSON serialization.
///
/// # Serialization
///
/// Uses `#[serde(tag = "type")]` with renamed variants to produce
/// JSON objects like `{"type": "text", "text": "..."}` matching the
/// loopctl message schema.
///
/// # Construction
///
/// Use the constructors [`text`](MessagePart::text),
/// [`tool_call`](MessagePart::tool_call),
/// [`tool_result`](MessagePart::tool_result), and
/// [`document_pdf`](MessagePart::document_pdf) rather than building
/// variants directly.
///
/// # Example
///
/// ```rust
/// use loopctl::message::{MessagePart};
/// let text_part = MessagePart::text("Hello");
/// let tool_part = MessagePart::tool_call("id1", "search", serde_json::json!({"q": "test"}));
/// let result_part = MessagePart::tool_result("id1", "search", "found 3 results", false);
/// ```
/// `#[non_exhaustive]` so new part kinds can arrive in minor
/// releases — matches need a `_` wildcard arm. The
/// [`ToolResult`](Self::ToolResult) variant is itself
/// `#[non_exhaustive]`; patterns over its fields keep using
/// `..`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
#[non_exhaustive]
pub enum MessagePart {
    /// Plain text content.
    ///
    /// Contains a UTF-8 text string generated by the model or
    /// provided by the user.
    #[serde(rename = "text")]
    Text {
        /// The text content of this part.
        ///
        /// May contain multiple lines. For streaming responses, this
        /// is the fully assembled text after all streaming deltas have been concatenated.
        text: String,
    },

    /// A base64-encoded image part.
    ///
    /// Images can be included in user messages for multimodal models.
    /// The [`ImageSource`] contains the MIME type and base64 data.
    ///
    /// Serialized as `{"type":"image","source":{...}}`.
    ///
    /// Note: image parts are only valid in [`Role::User`] messages;
    /// the API rejects them in assistant messages.
    #[serde(rename = "image")]
    Image {
        /// The image data and metadata.
        ///
        /// Contains the MIME type, encoding type, and base64-encoded
        /// image bytes. See [`ImageSource`] for details.
        source: ImageSource,
    },

    /// A document handed to the model as base64 bytes.
    ///
    /// Serialized as
    /// `{"type":"document","source":{"data":"…"},"media_type":"pdf"}`,
    /// with `title` present only when one was given. Like an image, a
    /// document part is only valid in [`Role::User`] messages, where the
    /// OpenAI, Anthropic and Gemini wires carry it — as a `file` part, a
    /// `document` block, and `inlineData` respectively, in part order
    /// beside the text. Anywhere else, and on Bedrock at either path, a
    /// request that includes one is refused before the wire with
    /// [`ApiError::config_validation`](crate::api::error::ApiError::config_validation)
    /// naming the wire, so a request never reaches a model without the
    /// document the host attached.
    #[serde(rename = "document")]
    Document {
        /// The document's bytes and nothing else, in standard base64.
        ///
        /// Held verbatim as delivered — no decode happens on construction —
        /// and read as a length only by
        /// [`document_bytes`](Self::document_bytes). See [`DocumentSource`]
        /// for the shape and what deserialization refuses.
        source: DocumentSource,

        /// The format of the bytes in `source`.
        ///
        /// The one variant of [`DocumentMediaType`]; the MIME name for it
        /// is the variant's [`as_mime`](DocumentMediaType::as_mime), never
        /// a guess made from the bytes.
        media_type: DocumentMediaType,

        /// A display name for the document, when the host gave one.
        ///
        /// A label for a host's reader — [`Display`](std::fmt::Display)
        /// prints it inside the part's bracket — and absent from the JSON
        /// entirely when `None`, so an untitled document serializes exactly
        /// as one that never had a title. Deserialization defaults it to
        /// `None` when the JSON lacks the key.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },

    /// A tool-call invocation by the assistant.
    ///
    /// When the model decides to call a tool, it emits a part with
    /// the tool's ID, name, and JSON input. The framework then
    /// executes the tool and sends the result back as a
    /// [`ToolResult`](Self::ToolResult) block.
    ///
    /// The correlation between a `ToolCall` and its `ToolResult` is
    /// done via the [`id`](Self::ToolCall.id) field, which must be
    /// unique within a single conversation turn.
    #[serde(rename = "tool_call")]
    ToolCall {
        /// Unique identifier for this tool invocation.
        ///
        /// Assigned by the API. Used to correlate the tool-call part
        /// with the corresponding [`ToolResult`](Self::ToolResult)
        /// part in the next message.
        id: String,

        /// The name of the tool being invoked.
        ///
        /// Must match one of the tool names provided in the request's
        /// `tools` parameter.
        name: String,

        /// The JSON input provided by the model for the tool.
        ///
        /// Structure depends on the tool's input schema. May be
        /// any JSON value (`Object`, `Array`, `String`, etc.).
        input: Value,

        /// The provider's signature over the call's reasoning, when the
        /// dialect attaches one to the call part itself.
        ///
        /// Gemini documents `thoughtSignature` as metadata that can
        /// ride any part — a function-call part carrying one is the
        /// continuity token for reasoning across a tool turn, so it is
        /// captured here and returned verbatim on the call part of the
        /// next **Gemini** request; every other dialect drops it at
        /// request-build time, its wire having no carrier for it
        /// (pinned per dialect). `None` for every dialect that signs
        /// nothing and for unsigned calls; never synthesized.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },

    /// The model's reasoning trace for an assistant turn.
    ///
    /// Accumulated from [`DeltaPart::Thinking`] fragments by the
    /// stream accumulator so the reasoning survives in conversation
    /// history. Providers decide at request-build time whether it is
    /// replayed: a signed part rides back natively when the provider's
    /// thinking mode is enabled (Anthropic requires the original block
    /// ahead of tool use on continuations), an unsigned part renders
    /// only when the client's reasoning-replay flag is set, and
    /// otherwise it is skipped — a turn's thinking is metadata about
    /// how the answer was reached, not part of the answer itself.
    ///
    /// [`DeltaPart::Thinking`]: crate::stream::DeltaPart::Thinking
    #[serde(rename = "thinking")]
    Thinking {
        /// The reasoning text, as streamed.
        ///
        /// Concatenated fragments in arrival order; empty when the
        /// turn's thinking carried something other than displayable
        /// reasoning — a redacted block (its opaque payload rides
        /// `redacted`) or a signature-only block.
        text: String,

        /// The provider's signature over the reasoning block.
        ///
        /// Latched from the delta that carries it and returned
        /// verbatim on continuation requests that replay this turn's
        /// thinking natively. `None` when the provider signs nothing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,

        /// The opaque payload of a redacted reasoning block.
        ///
        /// Set when the provider withheld the reasoning but demands
        /// its placeholder back on continuations; replayed verbatim.
        /// `None` for visible reasoning.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        redacted: Option<String>,
    },

    /// The result of a tool-call invocation.
    ///
    /// Sent back to the model with [`Role::User`] (per API convention)
    /// to provide the output of a tool execution. Contains the tool-call
    /// ID for correlation, the output content, and an optional error flag.
    ///
    /// After the agent executes a tool, it wraps the output in this
    /// variant and appends it to the conversation history so the model
    /// can reason about the output.
    #[serde(rename = "tool_result")]
    #[non_exhaustive]
    ToolResult {
        /// The ID of the tool-call part this result corresponds to.
        ///
        /// Must match the `id` from the original
        /// [`ToolCall`](MessagePart::ToolCall) block.
        call_id: String,

        /// The name of the tool that produced this result.
        ///
        /// Copied from the original [`ToolCall`](MessagePart::ToolCall)'s
        /// `name` field. Required by providers that correlate tool responses
        /// by function name (e.g. Gemini's `functionResponse`), in addition to
        /// the `call_id`. Defaults to an empty string when deserializing older
        /// data that predates this field.
        #[serde(default)]
        name: String,

        /// The output returned by the tool.
        ///
        /// Can be a simple string or a multipart response with
        /// multiple parts. See [`ToolContent`].
        output: ToolContent,

        /// Whether this result represents an error.
        ///
        /// `Some(true)` indicates the tool invocation failed. When
        /// `None` or `Some(false)`, the result is a success.
        is_error: Option<bool>,

        /// How compaction may treat this result's content.
        ///
        /// Forwarded by the engine from the tool's
        /// [`ToolOutput`](crate::tool::ToolOutput) at dispatch; `None`
        /// (also the value older serialized histories deserialize with)
        /// keeps today's compaction behavior. The compactors are the
        /// only readers — wire serializers never emit the field and
        /// loop semantics never consult it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        retention: Option<crate::tool::Retention>,
    },

    /// A server-side tool's use, result or citation, as the provider that
    /// ran it reported the block.
    ///
    /// Nothing in the loop dispatches a provider event: the provider's own
    /// search or code execution ran inside the request, and the block rides
    /// the history so the turn can be replayed and the host can read what
    /// the tool did. `provider` is the wire the block came from by this
    /// crate's name for the client (`"anthropic"`, `"gemini"`, `"openai"`),
    /// `kind` the provider's own spelling of the block, and `data` the
    /// block verbatim. Anthropic replays its own events in the next assistant
    /// turn, as its API requires of server-tool blocks; every other wire,
    /// and every wire for another provider's event, drops them when the
    /// request is built — the event stays in the history for the host.
    /// Read back through [`as_provider_event`](Self::as_provider_event).
    ///
    /// Serialized as
    /// `{"type":"provider_event","provider":"…","kind":"…","data":{…}}`.
    #[serde(rename = "provider_event")]
    ProviderEvent {
        /// The wire the event came from, by this crate's name for the client.
        ///
        /// Compared literally when a request is built, to decide whether
        /// the wire replays the event or drops it; a host-built part names
        /// the wire it wants the event replayed on, or any other name to
        /// keep it for itself.
        provider: String,

        /// The provider's own spelling of the block.
        ///
        /// The block's own `type` where it has one — `server_tool_use`,
        /// `web_search_tool_result` — and the field's name where the
        /// provider reports no block type — `grounding_metadata`,
        /// `url_citation`. Never translated from one vocabulary to another.
        kind: String,

        /// The block as the provider wrote it.
        ///
        /// Replayed byte-exact where a wire replays it and otherwise the
        /// host's to read: the crate inspects nothing inside it.
        data: Value,
    },
}

impl MessagePart {
    /// Create a text part.
    ///
    /// Constructor for the [`Text`](MessagePart::Text) variant.
    /// Accepts any type that implements `Into<String>`.
    ///
    /// # Arguments
    ///
    /// - `text` — The text content.
    ///
    /// # Returns
    ///
    /// A [`MessagePart::Text`] variant.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{MessagePart};
    /// let part = MessagePart::text("Hello, world!");
    /// assert!(part.is_text());
    /// ```
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Create a tool-call part.
    ///
    /// Used when constructing an assistant message that invokes a tool.
    /// The `id` must be unique within the conversation to allow
    /// correlation with the corresponding tool result.
    ///
    /// # Arguments
    ///
    /// - `id` — Unique identifier for this tool invocation.
    /// - `name` — The name of the tool to invoke.
    /// - `input` — The JSON input parameters for the tool.
    ///
    /// # Returns
    ///
    /// A [`MessagePart::ToolCall`] variant.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{MessagePart};
    /// let part = MessagePart::tool_call(
    ///     "tool_abc",
    ///     "read_file",
    ///     serde_json::json!({"path": "/tmp/test.txt"}),
    /// );
    /// assert!(part.is_tool_call());
    /// ```
    pub fn tool_call(id: impl Into<String>, name: impl Into<String>, input: Value) -> Self {
        Self::ToolCall {
            id: id.into(),
            name: name.into(),
            input,
            signature: None,
        }
    }

    /// Create a tool-call part carrying the provider's reasoning
    /// signature.
    ///
    /// The same shape as [`MessagePart::tool_call`] with the continuity
    /// token a reasoning model attached to the call itself — Gemini's
    /// `thoughtSignature` riding a function-call part. The signature is
    /// replayed verbatim on the call part of the next request and never
    /// synthesized; `None` says the call was unsigned, which is every
    /// other dialect's shape.
    ///
    /// # Arguments
    ///
    /// * `id` - The unique tool invocation identifier.
    /// * `name` - The name of the tool being invoked.
    /// * `input` - The JSON input provided by the model.
    /// * `signature` - The provider's signature over the call's
    ///   reasoning, when the dialect attaches one.
    ///
    /// # Returns
    ///
    /// A [`MessagePart::ToolCall`] variant carrying the signature.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{MessagePart};
    /// let part = MessagePart::tool_call_with_signature(
    ///     "tool_abc",
    ///     "read_file",
    ///     serde_json::json!({"path": "/tmp/test.txt"}),
    ///     Some("c2ln".to_string()),
    /// );
    /// assert!(part.is_tool_call());
    /// ```
    pub fn tool_call_with_signature(
        id: impl Into<String>,
        name: impl Into<String>,
        input: Value,
        signature: Option<String>,
    ) -> Self {
        Self::ToolCall {
            id: id.into(),
            name: name.into(),
            input,
            signature,
        }
    }

    /// Create a tool-result part.
    ///
    /// Used when sending the output of a tool execution back to the
    /// model. The `call_id` must match the `id` from the original
    /// [`ToolCall`](MessagePart::ToolCall) block.
    ///
    /// # Arguments
    ///
    /// - `call_id` — The ID of the tool invocation this output is for.
    /// - `name` — The name of the tool that produced this result.
    /// - `output` — The tool output (string or multipart).
    /// - `is_error` — Whether the tool invocation failed.
    ///
    /// # Returns
    ///
    /// A [`MessagePart::ToolResult`] variant.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{MessagePart};
    /// let part = MessagePart::tool_result(
    ///     "tool_abc",
    ///     "read_file",
    ///     "file contents here",
    ///     false,
    /// );
    /// assert!(part.is_tool_result());
    /// ```
    pub fn tool_result(
        call_id: impl Into<String>,
        name: impl Into<String>,
        output: impl Into<ToolContent>,
        is_error: bool,
    ) -> Self {
        Self::ToolResult {
            call_id: call_id.into(),
            name: name.into(),
            output: output.into(),
            is_error: Some(is_error),
            retention: None,
        }
    }

    /// Stamp a compaction retention class on a tool-result part,
    /// consuming `self`.
    ///
    /// The host-side path for the part's [`retention`] field: builds a
    /// history by hand and wants the compactors to treat the result as
    /// re-derivable or durable. A non-result part returns unchanged.
    /// The engine stamps the class automatically at dispatch — hosts
    /// need this only for seeded fixtures and resumed histories.
    ///
    /// [`retention`]: MessagePart::ToolResult
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::MessagePart;
    /// use loopctl::tool::Retention;
    ///
    /// let part = MessagePart::tool_result("c1", "Read", "body", false)
    ///     .with_retention(Retention::Requery);
    /// assert!(part.is_tool_result());
    /// ```
    #[must_use]
    pub fn with_retention(self, retention: crate::tool::Retention) -> Self {
        let Self::ToolResult {
            call_id,
            name,
            output,
            is_error,
            ..
        } = self
        else {
            return self;
        };
        Self::ToolResult {
            call_id,
            name,
            output,
            is_error,
            retention: Some(retention),
        }
    }

    /// Stamp an optional compaction retention class, consuming `self`.
    ///
    /// The `None`-passing twin of [`with_retention`](Self::with_retention):
    /// `None` leaves the part unclassed (today's compaction behavior),
    /// so a forwarding call site passes an `Option` through without
    /// branching.
    #[must_use]
    pub fn with_retention_opt(self, retention: Option<crate::tool::Retention>) -> Self {
        let Self::ToolResult {
            call_id,
            name,
            output,
            is_error,
            ..
        } = self
        else {
            return self;
        };
        Self::ToolResult {
            call_id,
            name,
            output,
            is_error,
            retention,
        }
    }

    /// Create a PDF document part.
    ///
    /// The bytes are taken as standard base64 and stored verbatim — no
    /// decoding happens on construction; [`document_bytes`](Self::document_bytes)
    /// is the size reader.
    ///
    /// # Arguments
    ///
    /// - `title` - A display name for the document, or `None` for an
    ///   untitled one.
    /// - `data` - The document's bytes, in standard base64.
    ///
    /// # Returns
    ///
    /// A [`Document`](MessagePart::Document) variant.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{DocumentMediaType, MessagePart};
    /// let part = MessagePart::document_pdf(Some("report.pdf"), "JVBERi0=");
    /// assert_eq!(part.document_bytes(), Some(5));
    /// ```
    #[must_use]
    pub fn document_pdf(title: Option<impl Into<String>>, data: impl Into<String>) -> Self {
        Self::Document {
            source: DocumentSource { data: data.into() },
            media_type: DocumentMediaType::Pdf,
            title: title.map(Into::into),
        }
    }

    /// The decoded size of a [`Document`](MessagePart::Document) part's bytes, as a floor.
    ///
    /// Read from the base64 length rather than by decoding: four base64
    /// characters carry three bytes, padding carries none, and a final
    /// short group counts only in whole bytes — so the figure is the size
    /// or one or two bytes under it, which is what a size display or a cap
    /// needs without paying for a decode. `None` for every other part.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::MessagePart;
    /// assert_eq!(MessagePart::document_pdf(None::<&str>, "AAECAw==").document_bytes(), Some(4));
    /// assert_eq!(MessagePart::text("hi").document_bytes(), None);
    /// ```
    #[must_use]
    pub fn document_bytes(&self) -> Option<u64> {
        let Self::Document { source, .. } = self else {
            return None;
        };
        base64_decoded_len(&source.data)
    }

    /// Create a provider event part: a server-side tool's block, as the
    /// provider that ran it reported it.
    ///
    /// Constructor for the [`ProviderEvent`](MessagePart::ProviderEvent)
    /// variant. `provider` is the wire the block came from by this crate's
    /// name for the client, `kind` the provider's spelling of the block, and
    /// `data` the block verbatim; the variant's docs say what each wire does
    /// with the part on the next request.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::MessagePart;
    ///
    /// let citation = MessagePart::provider_event(
    ///     "openai",
    ///     "url_citation",
    ///     serde_json::json!({ "url": "https://example.com", "title": "x" }),
    /// );
    /// assert_eq!(
    ///     citation
    ///         .as_provider_event()
    ///         .map(|(provider, kind, _)| (provider, kind)),
    ///     Some(("openai", "url_citation"))
    /// );
    /// ```
    #[must_use]
    pub fn provider_event(
        provider: impl Into<String>,
        kind: impl Into<String>,
        data: Value,
    ) -> Self {
        Self::ProviderEvent {
            provider: provider.into(),
            kind: kind.into(),
            data,
        }
    }

    /// The provider, kind and block of a
    /// [`ProviderEvent`](MessagePart::ProviderEvent) part, or `None`.
    ///
    /// The one reader for the variant's three fields, so a host reads a
    /// server tool's block without naming the enum's shape; `data` is the
    /// block exactly as the provider wrote it.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::MessagePart;
    ///
    /// let part = MessagePart::provider_event(
    ///     "gemini",
    ///     "grounding_metadata",
    ///     serde_json::json!({}),
    /// );
    /// let (_, kind, _) = part.as_provider_event().expect("a provider event");
    /// assert_eq!(kind, "grounding_metadata");
    /// assert!(MessagePart::text("plain").as_provider_event().is_none());
    /// ```
    #[must_use]
    pub fn as_provider_event(&self) -> Option<(&str, &str, &Value)> {
        match self {
            Self::ProviderEvent {
                provider,
                kind,
                data,
            } => Some((provider, kind, data)),
            _ => None,
        }
    }

    /// Returns `true` if this is a [`Text`](MessagePart::Text) block.
    ///
    /// Allows filtering or pattern matching on parts
    /// without a full `match` expression.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{MessagePart};
    /// let part = MessagePart::text("hello");
    /// assert!(part.is_text());
    /// ```
    #[must_use]
    pub const fn is_text(&self) -> bool {
        matches!(self, Self::Text { .. })
    }

    /// Returns `true` if this is a [`ToolCall`](MessagePart::ToolCall) block.
    ///
    /// Detects tool invocations in an assistant message
    /// to decide whether to enter the tool-execution loop.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{MessagePart};
    /// use serde_json::Value;
    /// let part = MessagePart::tool_call("id", "tool", Value::Null);
    /// assert!(part.is_tool_call());
    /// ```
    #[must_use]
    pub const fn is_tool_call(&self) -> bool {
        matches!(self, Self::ToolCall { .. })
    }

    /// Returns `true` if this is a [`ToolResult`](MessagePart::ToolResult) block.
    ///
    /// Identifies tool results in a conversation history.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{MessagePart};
    /// let part = MessagePart::tool_result("id", "search", "output", false);
    /// assert!(part.is_tool_result());
    /// ```
    #[must_use]
    pub const fn is_tool_result(&self) -> bool {
        matches!(self, Self::ToolResult { .. })
    }

    /// Get the text content if this is a [`Text`](MessagePart::Text) block.
    ///
    /// Returns `Some(&str)` for text parts, `None` for all other
    /// variants. Extracts the text from a known-text part.
    ///
    /// # Returns
    ///
    /// `Some(text)` if this is a text part, `None` otherwise.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{MessagePart};
    /// use serde_json::Value;
    /// let part = MessagePart::text("hello");
    /// assert_eq!(part.as_text(), Some("hello"));
    ///
    /// let tool = MessagePart::tool_call("id", "tool", Value::Null);
    /// assert_eq!(tool.as_text(), None);
    /// ```
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text { text } => Some(text),
            _ => None,
        }
    }
}

/// Source data for an image part in loopctl API format.
///
/// Represents a base64-encoded image with its MIME type. Serialized
/// as:
///
/// ```json
/// { "type": "base64", "media_type": "image/png", "data": "..." }
/// ```
///
/// Use [`new_base64`](ImageSource::new_base64) to construct from
/// a MIME type and raw base64 data.
///
/// # Construction
///
/// Always use [`new_base64`](ImageSource::new_base64) rather than
/// building the struct directly — it ensures the `encoding` field
/// is set correctly.
///
/// # Example
///
/// ```rust
/// use loopctl::message::{ImageSource};
/// let source = ImageSource::new_base64("image/png", "iVBORw0KGgo...");
/// assert_eq!(source.media_type, "image/png");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageSource {
    /// The encoding type for the image data.
    ///
    /// LLM APIs always use `"base64"`.
    pub encoding: String,

    /// MIME type of the image (e.g. `"image/png"`, `"image/jpeg"`, `"image/webp"`).
    ///
    /// Must be one of the supported types for the model being used.
    /// Used by the API to correctly decode the base64 data.
    pub media_type: String,

    /// Base64-encoded image data.
    ///
    /// The raw bytes of the image encoded as a base64 string. Should
    /// not include a data-URI prefix — only the base64 payload.
    pub data: String,
}

impl ImageSource {
    /// Create a new base64 image source.
    ///
    /// Sets the `encoding` to `"base64"` automatically.
    /// Standard construction method for image sources in loopctl API format.
    ///
    /// # Arguments
    ///
    /// - `media_type` — The MIME type (e.g. `"image/png"`).
    /// - `data` — The base64-encoded image data.
    ///
    /// # Returns
    ///
    /// An [`ImageSource`] ready to use in an [`Image`](MessagePart::Image) block.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{ImageSource};
    /// let source = ImageSource::new_base64("image/png", "iVBORw0KGgo...");
    /// assert_eq!(source.encoding, "base64");
    /// ```
    #[must_use]
    pub fn new_base64(media_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self {
            encoding: "base64".into(),
            media_type: media_type.into(),
            data: data.into(),
        }
    }
}

/// Content that can be returned from a tool invocation.
///
/// Supports both simple string results and multipart results with
/// multiple parts (text and images).
///
/// Serialized using `#[serde(untagged)]` so that a plain string
/// is represented directly in JSON, while a multipart result
/// is serialized as an array of [`ToolContentPart`] objects.
///
/// # Construction
///
/// Use [`from_string`](ToolContent::from_string) for simple
/// text results or [`from_multipart`](ToolContent::from_multipart)
/// for multi-part results. Both `String` and `&str` implement
/// `Into<ToolContent>` for ergonomic conversion.
///
/// # Default
///
/// The [`Default`] implementation produces an empty string result,
/// equivalent to `ToolContent::from_string("")`.
///
/// # Example
///
/// ```rust
/// use loopctl::message::{ToolContent, ToolContentPart};
/// // Simple string result
/// let simple = ToolContent::from_string("File found: test.txt");
///
/// // Multipart result with multiple parts
/// let multipart = ToolContent::from_multipart(vec![
///     ToolContentPart::text("Line 1"),
///     ToolContentPart::text("Line 2"),
/// ]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolContent {
    /// A simple string result.
    ///
    /// Returned by tools that produce plain text output.
    Text(String),

    /// A multipart result with multiple parts.
    ///
    /// Used when a tool needs to return mixed content (text + images)
    /// or multiple text segments.
    Multipart(Vec<ToolContentPart>),
}

impl ToolContent {
    /// Create a simple string result.
    ///
    /// Wraps the given text in the [`Text`](Self::Text) variant.
    ///
    /// # Arguments
    ///
    /// - `s` — The text content of the result.
    ///
    /// # Returns
    ///
    /// A [`ToolContent::Text`] variant.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{ToolContent};
    /// let content = ToolContent::from_string("Done!");
    /// assert!(content.is_string());
    /// ```
    #[must_use]
    pub fn from_string(s: impl Into<String>) -> Self {
        Self::Text(s.into())
    }

    /// Create a multipart result with multiple parts.
    ///
    /// Use this when a tool needs to return more than plain text —
    /// for example, text combined with images.
    ///
    /// # Arguments
    ///
    /// - `parts` — The [`ToolContentPart`]s that make up the result.
    ///
    /// # Returns
    ///
    /// A [`ToolContent::Multipart`] variant.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{ToolContent, ToolContentPart};
    /// let content = ToolContent::from_multipart(vec![
    ///     ToolContentPart::text("file1.txt"),
    ///     ToolContentPart::text("file2.txt"),
    /// ]);
    /// ```
    #[must_use]
    pub const fn from_multipart(parts: Vec<ToolContentPart>) -> Self {
        Self::Multipart(parts)
    }

    /// Returns `true` if this is a simple string result.
    ///
    /// Branches on how to process or display the result.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{ToolContent};
    /// let content = ToolContent::from_string("ok");
    /// assert!(content.is_string());
    /// ```
    #[must_use]
    pub const fn is_string(&self) -> bool {
        matches!(self, Self::Text(_))
    }
}

/// Produces a [`Default`] value for [`ToolContent`].
///
/// Returns an empty [`String`](ToolContent::Text) variant,
/// which is the neutral starting point for tool results. Used when
/// building responses incrementally or initializing result storage.
///
/// # Example
///
/// ```rust
/// use loopctl::message::{ToolContent};
/// let content = ToolContent::default();
/// assert!(content.is_string());
/// assert_eq!(content.to_string(), "");
/// ```
impl Default for ToolContent {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

impl From<String> for ToolContent {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl From<&str> for ToolContent {
    fn from(s: &str) -> Self {
        Self::Text(s.to_owned())
    }
}

impl fmt::Display for ToolContent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(s) => write!(f, "{s}"),
            Self::Multipart(parts) => {
                let texts: Vec<&str> = parts
                    .iter()
                    .filter_map(|part| {
                        if let ToolContentPart::Text { text } = part {
                            Some(text.as_str())
                        } else {
                            None
                        }
                    })
                    .collect();
                write!(f, "{}", texts.join("\n"))
            }
        }
    }
}

/// The bytes of a [`Document`](MessagePart::Document) part, in standard base64.
///
/// Serialized as `{ "data": "..." }`. Only the `data` member is accepted
/// (`deny_unknown_fields`), so a payload that grew a second field fails
/// at the edge instead of losing it silently; a part that deserializes
/// carries exactly what the wire said. The string is stored verbatim —
/// no decoding happens on construction — and
/// [`document_bytes`](MessagePart::document_bytes) is the one reader
/// that interprets its length.
///
/// # Example
///
/// ```rust
/// use loopctl::message::DocumentSource;
/// let source = DocumentSource { data: "JVBERi0=".to_string() };
/// assert_eq!(source.data, "JVBERi0=");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocumentSource {
    /// The document's bytes as a standard base64 string, `=` padding included.
    ///
    /// Stored exactly as received and never decoded on construction; its
    /// length is the only thing read from it here, by
    /// [`document_bytes`](MessagePart::document_bytes), which turns the
    /// character count into a decoded-size floor.
    pub data: String,
}

/// The format of a [`Document`](MessagePart::Document) part's bytes.
///
/// Serialized in `snake_case` (`"pdf"`); a value outside the vocabulary
/// fails to deserialize, so a recording can never mislabel a format.
/// Ask [`as_mime`](Self::as_mime) for the name a provider is told.
///
/// # Example
///
/// ```rust
/// use loopctl::message::DocumentMediaType;
/// assert_eq!(DocumentMediaType::Pdf.as_mime(), "application/pdf");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocumentMediaType {
    /// A PDF document, `application/pdf` to a provider.
    ///
    /// The one format the type names; [`as_mime`](Self::as_mime)
    /// is the MIME string for it, and on the wire the variant is `"pdf"` in
    /// `snake_case`.
    Pdf,
}

impl DocumentMediaType {
    /// The MIME type of a document in this format.
    ///
    /// The name a provider's wire is told the bytes are; stable for the
    /// life of the variant.
    #[must_use]
    pub const fn as_mime(self) -> &'static str {
        match self {
            Self::Pdf => "application/pdf",
        }
    }
}

/// A part of a Multipart [`ToolContent`].
///
/// Represents a single piece of content within a multi-part tool result.
/// Currently supports images (via [`ImageSource`]) and text.
///
/// # Construction
///
/// Use [`text`](ToolContentPart::text) or [`image`](ToolContentPart::image)
/// constructors rather than building variants directly.
///
/// # Example
///
/// ```rust
/// use loopctl::message::{ImageSource, ToolContent, ToolContentPart};
/// let text_part = ToolContentPart::text("Screenshot analysis:");
/// let img_part = ToolContentPart::image(ImageSource::new_base64("image/png", "..."));
/// let content = ToolContent::from_multipart(vec![text_part, img_part]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolContentPart {
    /// An image part within a Multipart tool result.
    ///
    /// Contains the base64-encoded image data. Used by tools
    /// that capture screenshots or generate images.
    Image {
        /// The image data and metadata.
        ///
        /// See [`ImageSource`] for the structure and supported formats.
        /// The [`ImageSource::encoding`] will always be `"base64"`.
        source: ImageSource,
    },

    /// A text part within a Multipart tool result.
    ///
    /// Contains a plain text string.
    Text {
        /// The text content of this part.
        ///
        /// May contain multiple lines. Joined with other text parts
        /// by [`ToolContent`]'s [`Display`](fmt::Display) impl.
        text: String,
    },
}

impl ToolContentPart {
    /// Create a text part.
    ///
    /// Constructor for the [`Text`](ToolContentPart::Text) variant.
    /// Use to build individual text segments within a
    /// [`ToolContent::Multipart`] result.
    ///
    /// # Arguments
    ///
    /// - `text` — The text content. Accepts any type that implements
    ///   `Into<String>` (e.g. `&str`, `String`).
    ///
    /// # Returns
    ///
    /// A [`ToolContentPart::Text`] variant.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{ToolContentPart};
    /// let part = ToolContentPart::text("result: 42");
    /// ```
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Create an image part.
    ///
    /// Use when a tool result includes image data alongside text.
    /// Combine with [`ToolContentPart::text`] parts via
    /// [`ToolContent::from_multipart`] to produce a multi-part
    /// result containing both text and images.
    ///
    /// # Arguments
    ///
    /// - `source` — The [`ImageSource`] containing the image data.
    ///   Construct with [`ImageSource::new_base64`].
    ///
    /// # Returns
    ///
    /// A [`ToolContentPart::Image`] variant.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::message::{ImageSource, ToolContentPart};
    /// let part = ToolContentPart::image(ImageSource::new_base64("image/png", "..."));
    /// ```
    #[must_use]
    pub const fn image(source: ImageSource) -> Self {
        Self::Image { source }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_message_user_shortcut() {
        let msg = Message::user("Hello");
        assert_eq!(msg.role, Role::User);
        assert_eq!(msg.parts.len(), 1);
        assert_eq!(msg.parts[0].as_text(), Some("Hello"));
    }

    #[test]
    fn test_message_assistant_shortcut() {
        let msg = Message::assistant("Hi there!");
        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(msg.parts.len(), 1);
    }

    #[test]
    fn test_message_display() {
        let msg = Message::user("Hello world");
        assert_eq!(msg.to_string(), "Hello world");
    }

    #[test]
    fn test_message_display_with_tool_call() {
        let msg = Message {
            role: Role::Assistant,
            parts: vec![MessagePart::tool_call(
                "id1",
                "read_file",
                serde_json::json!({"path": "/tmp/test.txt"}),
            )],
        };
        let display = msg.to_string();
        assert!(display.contains("Tool: read_file"));
    }

    #[test]
    fn test_role_display() {
        assert_eq!(Role::User.to_string(), "user");
        assert_eq!(Role::Assistant.to_string(), "assistant");
    }

    #[test]
    fn test_part_helpers() {
        let text = MessagePart::text("hello");
        assert!(text.is_text());
        assert!(!text.is_tool_call());
        assert_eq!(text.as_text(), Some("hello"));

        let tool_call = MessagePart::tool_call("id", "tool", serde_json::json!({}));
        assert!(tool_call.is_tool_call());
        assert!(!tool_call.is_text());
        assert!(tool_call.as_text().is_none());

        let tool_result = MessagePart::tool_result("id", "tool", "ok", false);
        assert!(tool_result.is_tool_result());
    }

    #[test]
    fn test_image_source() {
        let src = ImageSource::new_base64("image/png", "iVBOR...");
        assert_eq!(src.encoding, "base64");
        assert_eq!(src.media_type, "image/png");
    }

    #[test]
    fn test_tool_result_from_string() {
        let result: ToolContent = "hello".into();
        assert!(result.is_string());
        assert_eq!(result.to_string(), "hello");
    }

    #[test]
    fn tool_result_deserializes_without_name_field() {
        let json = r#"{"type":"tool_result","call_id":"tc_1","output":"ok","is_error":false}"#;
        let part: MessagePart =
            serde_json::from_str(json).expect("old data without name must parse");
        match part {
            MessagePart::ToolResult { call_id, name, .. } => {
                assert_eq!(call_id, "tc_1");
                assert_eq!(name, "");
            }
            other => panic!("expected ToolResult, got {other:?}"),
        }
    }

    #[test]
    fn test_tool_result_default() {
        let result = ToolContent::default();
        assert!(result.is_string());
    }

    #[test]
    fn test_tool_result_part_text() {
        let part = ToolContentPart::text("output");
        match &part {
            ToolContentPart::Text { text } => assert_eq!(text, "output"),
            ToolContentPart::Image { .. } => panic!("expected text part"),
        }
    }

    #[test]
    fn test_message_serialization() {
        let msg = Message::user("test");
        let json = serde_json::to_string(&msg).unwrap();
        let deserialized: Message = serde_json::from_str(&json).unwrap();
        assert_eq!(msg.role, deserialized.role);
    }

    #[test]
    fn test_part_serialization_roundtrip() {
        let parts = vec![
            MessagePart::text("hello"),
            MessagePart::tool_call("id1", "my_tool", serde_json::json!({"key": "value"})),
        ];
        let json = serde_json::to_string(&parts).unwrap();
        let back: Vec<MessagePart> = serde_json::from_str(&json).unwrap();
        assert_eq!(parts.len(), back.len());
    }

    #[test]
    fn test_tool_result_multipart_display() {
        let result = ToolContent::from_multipart(vec![
            ToolContentPart::text("line 1"),
            ToolContentPart::text("line 2"),
        ]);
        assert_eq!(result.to_string(), "line 1\nline 2");
    }

    #[test]
    fn test_tool_result_image_only_multipart_renders_no_text() {
        let result = ToolContent::from_multipart(vec![ToolContentPart::image(
            ImageSource::new_base64("image/png", "aGVsbG8="),
        )]);
        assert_eq!(
            result.to_string(),
            "",
            "a result carrying only images renders no text: Display keeps text parts alone"
        );
    }

    #[test]
    fn test_role_system_serializes_snake_case() {
        let s = serde_json::to_string(&Role::System).expect("System serializes");
        assert_eq!(s, "\"system\"");
    }

    #[test]
    fn test_role_system_display() {
        assert_eq!(Role::System.to_string(), "system");
    }

    #[test]
    fn test_role_system_round_trips() {
        let parsed: Role =
            serde_json::from_str("\"system\"").expect("\"system\" deserializes to a Role");
        assert_eq!(parsed, Role::System);
    }

    #[test]
    fn test_document_part_serde_round_trips() {
        let json =
            r#"{"type":"document","source":{"data":"JVBERi0="},"media_type":"pdf","title":"x"}"#;
        let part: MessagePart = serde_json::from_str(json).expect("a document part deserializes");
        match &part {
            MessagePart::Document {
                source,
                media_type,
                title,
            } => {
                assert_eq!(source.data, "JVBERi0=");
                assert_eq!(*media_type, DocumentMediaType::Pdf);
                assert_eq!(title.as_deref(), Some("x"));
            }
            other => panic!("expected a document part, got {other:?}"),
        }
        assert_eq!(
            serde_json::to_string(&MessagePart::document_pdf(Some("x"), "JVBERi0=")).unwrap(),
            json,
            "the constructor serializes to the wire shape"
        );
        assert_eq!(
            serde_json::to_string(&part).unwrap(),
            json,
            "identical JSON back"
        );

        let untitled = MessagePart::document_pdf(None::<String>, "AAECAw==");
        let text = serde_json::to_string(&untitled).unwrap();
        assert_eq!(
            text, r#"{"type":"document","source":{"data":"AAECAw=="},"media_type":"pdf"}"#,
            "no title key when none was given"
        );
        let read_back: MessagePart =
            serde_json::from_str(&text).expect("an untitled document deserializes");
        assert!(
            matches!(&read_back, MessagePart::Document { title: None, .. }),
            "a JSON without the title key reads back as untitled: {read_back:?}"
        );

        assert!(
            serde_json::from_str::<MessagePart>(
                r#"{"type":"document","source":{"data":"AA=="},"media_type":"docx"}"#
            )
            .is_err(),
            "a media type outside the vocabulary is refused, never relabelled"
        );
        assert!(
            serde_json::from_str::<MessagePart>(
                r#"{"type":"document","source":{"data":"AA==","encoding":"base64"},"media_type":"pdf"}"#
            )
            .is_err(),
            "a source with a field beyond `data` is refused at the edge"
        );
        assert_eq!(DocumentMediaType::Pdf.as_mime(), "application/pdf");
    }

    #[test]
    fn test_provider_event_part_serde_round_trips() {
        let json = r#"{"type":"provider_event","provider":"anthropic","kind":"server_tool_use","data":{"id":"srvtoolu_1","name":"web_search"}}"#;
        let part: MessagePart = serde_json::from_str(json).expect("a provider event deserializes");
        match &part {
            MessagePart::ProviderEvent {
                provider,
                kind,
                data,
            } => {
                assert_eq!(provider, "anthropic");
                assert_eq!(kind, "server_tool_use");
                assert_eq!(data["id"], "srvtoolu_1");
            }
            other => panic!("expected a provider event, got {other:?}"),
        }
        assert_eq!(
            serde_json::to_string(&part).expect("serializes"),
            json,
            "the wire shape is the type tag and the three fields, in order"
        );
        assert_eq!(
            serde_json::to_string(&MessagePart::provider_event(
                "anthropic",
                "server_tool_use",
                serde_json::json!({ "id": "srvtoolu_1", "name": "web_search" }),
            ))
            .expect("serializes"),
            json,
            "the constructor serializes to the same shape"
        );
        assert!(
            serde_json::from_str::<MessagePart>(r#"{"type":"provider_event_unknown"}"#).is_err(),
            "a type outside the vocabulary is refused, never read as another part"
        );
        assert!(
            serde_json::from_str::<MessagePart>(
                r#"{"type":"provider_event","provider":"anthropic","kind":"x"}"#
            )
            .is_err(),
            "the block is required: the part is the provider's words, and none are droppable"
        );
    }

    #[test]
    fn test_document_bytes_estimates_from_base64_length() {
        assert_eq!(
            MessagePart::document_pdf(None::<String>, "AAEC").document_bytes(),
            Some(3)
        );
        assert_eq!(
            MessagePart::document_pdf(None::<String>, "AAECAw==").document_bytes(),
            Some(4),
            "`==` padding carries no bytes and is ignored: six data characters are four bytes"
        );
        assert_eq!(
            MessagePart::document_pdf(None::<String>, "AAECAw==\n").document_bytes(),
            Some(4),
            "a line break after the data counts nothing"
        );
        assert_eq!(
            MessagePart::document_pdf(None::<String>, "AAEC Aw==").document_bytes(),
            Some(4),
            "nor does a space inside it"
        );
        assert_eq!(
            MessagePart::document_pdf(None::<String>, "JVBERi0=").document_bytes(),
            Some(5),
            "a final short group counts only in whole bytes: seven characters are five bytes"
        );
        assert_eq!(
            MessagePart::document_pdf(None::<String>, "").document_bytes(),
            Some(0)
        );
        assert_eq!(
            MessagePart::document_pdf(None::<String>, "A").document_bytes(),
            Some(0)
        );

        assert_eq!(MessagePart::text("hi").document_bytes(), None);
        assert_eq!(
            MessagePart::tool_call("t", "n", serde_json::Value::Null).document_bytes(),
            None
        );
        assert_eq!(
            MessagePart::tool_result("t", "n", "out", false).document_bytes(),
            None
        );
    }

    #[test]
    fn test_document_display_names_title_mime_and_size() {
        let kib = format!("{}==", "A".repeat(1366));
        let titled = Message::new(
            Role::User,
            vec![MessagePart::document_pdf(Some("report.pdf"), kib)],
        );
        assert_eq!(
            titled.to_string(),
            "[document report.pdf (application/pdf, 1 KiB)]"
        );

        let untitled = MessagePart::document_pdf(None::<String>, "AAECAw==");
        let msg = Message::new(Role::User, vec![untitled]);
        assert_eq!(
            msg.to_string(),
            "[document untitled (application/pdf, 4 B)]"
        );

        let alongside = Message::new(
            Role::User,
            vec![
                MessagePart::text("see attached"),
                msg.parts.into_iter().next().unwrap(),
            ],
        );
        assert_eq!(
            alongside.to_string(),
            "see attached\n[document untitled (application/pdf, 4 B)]",
            "a document renders on its own line beside the text"
        );
    }

    #[test]
    fn test_tool_call_parts_ignore_document_parts() {
        let msg = Message::new(
            Role::User,
            vec![
                MessagePart::document_pdf(Some("a.pdf"), "AAEC"),
                MessagePart::text("text"),
            ],
        );
        assert!(msg.tool_call_parts().is_empty());
        assert_eq!(msg.text_content(), "text", "a document is not text");
        assert_eq!(msg.parts[0].as_text(), None);
    }

    #[test]
    fn test_format_size_picks_the_unit_and_shows_a_decimal_only_when_not_whole() {
        assert_eq!(format_size(0), "0 B");
        assert_eq!(format_size(1023), "1023 B");
        assert_eq!(format_size(1024), "1 KiB");
        assert_eq!(format_size(1536), "1.5 KiB");
        assert_eq!(format_size(1024 * 1024), "1 MiB");
        assert_eq!(format_size(1024 * 1024 + 512 * 1024), "1.5 MiB");
        assert_eq!(format_size(3 * 1024 * 1024), "3 MiB");
    }
}
