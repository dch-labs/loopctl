//! LLM provider clients.
//!
//! This module provides ready-to-use [`ApiClient`](crate::api::ApiClient)
//! implementations for common LLM providers. Each provider is behind a
//! feature flag so you only compile what you need.
//!
//! # Feature Flags
//!
//! | Provider     | Feature    | API Format              |
//! |--------------|------------|-------------------------|
//! | OpenAI       | `openai`   | OpenAI Chat Completions |
//! | Anthropic    | `anthropic`| Anthropic Messages      |
//! | Gemini       | `gemini`   | Google Gemini           |
//! | Ollama       | `ollama`   | OpenAI-compatible       |
//! | `DeepSeek`   | `deepseek` | OpenAI-compatible       |
//! | `Grok` (xAI) | `grok`     | OpenAI-compatible       |
//! | `Z.ai`       | `zai`      | Anthropic Messages      |
//! | Azure OpenAI | `azure`    | OpenAI-compatible       |
//! | Moonshot AI  | `moonshot` | OpenAI-compatible       |
//! | AWS Bedrock  | `bedrock`  | Bedrock Converse/native |
//! | Self-hosted  | any        | OpenAI-compatible       |
//!
//! Any provider that exposes an OpenAI-compatible Chat Completions API
//! can use [`OpenAiClient`] with a custom base URL. The convenience
//! constructors below pre-configure the correct endpoints; each profile
//! also exposes a `*_builder()` function returning the underlying client
//! builder with the provider's facts pre-seeded, so configuration-driven
//! hosts can apply their own precedence (config over environment,
//! explicit timeouts) without re-encoding endpoints or environment
//! variable names.
//!
//! # Quick Start
//!
//! ```rust,ignore
//! // ignore — constructing the client reads its credential from the environment
//! use loopctl::provider;
//! use loopctl::engine::BareLoop;
//! use loopctl::engine::RunConfig;
//! use loopctl::engine::core::Loop;
//!
//! // OpenAI:
//! let client = provider::OpenAiClient::from_env()?;
//!
//! // DeepSeek:
//! let client = provider::deepseek()?;
//!
//! // Anthropic:
//! let client = provider::AnthropicClient::from_env()?;
//!
//! // Gemini:
//! let client = provider::GeminiClient::from_env()?;
//!
//! // Ollama (local):
//! let client = provider::ollama("llama3")?;
//!
//! // Self-hosted (vLLM, LM Studio, etc.):
//! let client = provider::self_hosted("http://localhost:8080/v1", "my-model")?;
//!
//! let agent = BareLoop::new(
//!     std::sync::Arc::new(client),
//!     tool_registry,
//!     config,
//! );
//! let result = agent.run("Hello!", &RunConfig::default()).await?;
//! ```
//!
//! # Debugging a provider incident
//!
//! When a provider 429s or 500s, two things the support desk will ask
//! for ride the very response that failed: the **request id** and the
//! **rate-limit state** at that moment. The clients read both at HTTP
//! time and preserve them, so nothing needs reconstructing from a log
//! afterwards:
//!
//! - [`ApiError::provider_meta`](crate::api::error::ApiError::provider_meta)
//!   on any wire failure carries the
//!   [`ProviderMeta`](crate::api::error::ProviderMeta) — the request id
//!   (from `x-amzn-requestid`, `x-request-id`, `openai-request-id`,
//!   `apiproxy-id`, `cf-ray`, … first present wins) and the verbatim
//!   `x-ratelimit-*` / `rate-limit-*` family. A failed error's `Display`
//!   ends with `[req <id>]` when an id was captured, so the id survives
//!   into whatever text the incident leaves behind. **Paste the id.**
//! - Every HTTP client ([`OpenAiClient`], [`AnthropicClient`],
//!   [`GeminiClient`], [`BedrockClient`]) answers `last_rate_limit()`
//!   with the snapshot from its most recent response — successes
//!   included, because the interesting question is often what the quota
//!   said on the 200 next to the 429. The accessor is advisory and
//!   per-response: `None` means **unreported**, never a measured zero
//!   (local servers rarely send any of these headers, and for them
//!   everything here stays `None`).
//! - Mid-stream failures name their request too: the id captured when
//!   the stream opened rides the error a mid-stream error frame or a
//!   dropped connection produces, and a Bedrock frame carrying its own
//!   `x-amzn-requestid` outranks the response-level one — that id names
//!   the frame that actually failed.
//!
//! The capture is observability only: it changes no classification, no
//! retry decision, and nothing about error text when the provider sends
//! no headers. Remaining quota is *reported* here, never *acted on* —
//! a `remaining: 1` does not preempt the retry ladder.

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use crate::api::error::ApiError;
#[cfg(any(feature = "anthropic", feature = "gemini"))]
use crate::message::{MessagePart, Role};
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
use futures::StreamExt;
#[cfg(any(feature = "anthropic", feature = "gemini"))]
use serde_json::Value;
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use std::time::Duration;

// SSE line-framing shared by every streaming provider. Each provider keeps
// its own event-extraction logic (`next_data` / `next_event`); the struct,
// `from_response`, `take_line`, and the buffer-overflow guard live here.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
mod sse;

// Provider response-header forensics: request-id and rate-limit
// capture at HTTP time, the advisory per-client snapshot slot, and the
// failure telemetry events. One implementation, every provider inherits.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
mod forensics;

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) use forensics::RateLimitSlot;

#[cfg(feature = "providers")]
pub mod transport;

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use crate::transport::{Header, HttpTransport, TransportRequest, TransportResponse};
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use std::sync::Arc;

/// Extract the payload of an SSE `data:` field line, or `None` for any other
/// line.
///
/// The SSE specification allows zero or one space after the field colon, so
/// both the spaced form (`data: {...}`) that first-party endpoints send and
/// the compact form (`data:{...}`) that some OpenAI/Anthropic-compatible
/// servers emit are accepted. Exactly one leading space is removed — a second
/// space is payload, not framing. Shared by every provider's event reader so
/// the rule cannot drift between them.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
fn sse_data_payload(line: &str) -> Option<&str> {
    let payload = line.strip_prefix("data:")?;
    Some(payload.strip_prefix(' ').unwrap_or(payload))
}

/// Extract the event name of an SSE `event:` field line, or `None` for any
/// other line.
///
/// Applies the same one-optional-space rule as [`sse_data_payload`]: the
/// spec allows zero or one space after the field colon, and a second space
/// is part of the name. Used by the Anthropic event reader, which pairs an
/// `event:` line with its `data:` payload before dispatching — a compact
/// `event:` line there previously dispatched under an empty type, dropping
/// the whole event.
#[cfg(feature = "anthropic")]
fn sse_event_type(line: &str) -> Option<&str> {
    let event = line.strip_prefix("event:")?;
    Some(event.strip_prefix(' ').unwrap_or(event))
}

/// The replayable tail of a reasoning trace.
///
/// Conclusions arrive last, so an over-long trace keeps its tail and
/// drops its head; the cap bounds a pathological turn's replay size
/// without losing the part the next turn needs most. Shared by the
/// OpenAI and Anthropic replay renderers so the cap cannot drift
/// between the two dialects.
#[cfg(any(feature = "openai", feature = "anthropic"))]
pub(super) fn replay_reasoning_tail(text: &str) -> String {
    const MAX_REPLAY_REASONING_CHARS: usize = 32_768;
    let count = text.chars().count();
    if count <= MAX_REPLAY_REASONING_CHARS {
        return text.to_string();
    }
    text.chars()
        .skip(count.saturating_sub(MAX_REPLAY_REASONING_CHARS))
        .collect()
}

/// Record what happened to a reasoning block on its way to the wire.
///
/// `action` names the outcomes the converters can produce: `native` (the
/// block rides back in the provider's own thinking shape), `as_text` (it
/// rides back as text because the host enabled reasoning replay — the
/// Messages converter wraps it in a `<thinking>` block, the OpenAI converter
/// sends the tail through its reasoning field), and `skipped` (it rides back
/// as nothing). Counted one
/// event per block per request, so the ratio between the actions is the
/// ratio of reasoning the model can see to reasoning it cannot. Called by
/// the four dialects that decide the question over their own history at
/// all — OpenAI, Anthropic, Gemini, and Bedrock Converse. Gemini echoes a
/// signed thought part natively and skips an unsigned one; Bedrock
/// Converse echoes a signed or redacted `reasoningContent` block natively
/// and books unsigned thinking `skipped`, while Bedrock's Messages-shaped
/// request folds the history through the Anthropic converter above and
/// books it there. So on a Bedrock build the two rows answer for
/// whichever shape the request took, not for the client as a whole.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(super) fn record_reasoning_block(action: &'static str) {
    tracing::debug!(
        target: "loopctl::metrics",
        metric = "loopctl.reasoning.blocks",
        action,
        "a reasoning block was classified for this request"
    );
}

/// Record a reasoning block that reached the wire and was withheld.
///
/// The `skipped` outcome as its own series, because it is the one an
/// operator acts on: a host that turned reasoning replay off, a run at an
/// effort that budgets no thinking block, or a provider with no reasoning
/// channel at all silently loses every prior turn's reasoning from the
/// context the model sees. The counter makes that configuration visible
/// without block-level tracing. One event per block, alongside the
/// [`record_reasoning_block`] event that names the same block `skipped`.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(super) fn record_reasoning_skip() {
    tracing::debug!(
        target: "loopctl::metrics",
        metric = "loopctl.reasoning.redaction_skips",
        "a reasoning block reached the wire and rode back as nothing"
    );
}

/// Maximum accepted response body size (10 MB).
///
/// Guards against unbounded memory growth from a misbehaving or hostile
/// provider that returns a very large non-streaming response. Enforced
/// *before* the body is fully materialized — see
/// [`read_bounded_body`](crate::provider::read_bounded_body).
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
pub(super) const MAX_RESPONSE_BODY: usize = 10 * 1024 * 1024;

/// Read a response body, rejecting it before peak memory is exceeded.
///
/// Shared guard used by every provider's non-streaming path. Two checks
/// bound memory:
///
/// 1. **Pre-read (`Content-Length`)** — when the header is present and
///    exceeds [`MAX_RESPONSE_BODY`], the body is rejected without reading a
///    single byte. A hostile provider advertising a huge body never allocates
///    it.
/// 2. **Streaming cap** — for responses without `Content-Length` (chunked
///    transfer), the body is read chunk by chunk and the read aborts the
///    moment the running total crosses [`MAX_RESPONSE_BODY`], so peak memory
///    never exceeds the cap by more than one chunk.
///
/// Replaces the old `resp.bytes().await` + post-hoc length check, which
/// materialized the full body before the guard could fire.
///
/// # Errors
///
/// Returns [`ApiError`] when the body exceeds [`MAX_RESPONSE_BODY`] (either
/// via the header pre-check or the streaming cap), or on a transport error
/// reading the body: a chunk failure the request's own deadline cut comes
/// back as it arrived — the `request timed out` prefix intact, so
/// [`ApiError::is_timeout`] answers the same before and after the headers
/// — and any other failure is wrapped with the reading context.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
pub(super) async fn read_bounded_body(
    response: TransportResponse,
) -> Result<bytes::Bytes, ApiError> {
    let mut response = response;
    if let Some(len) = response.content_length()
        && usize::try_from(len).map_or(true, |n| n > MAX_RESPONSE_BODY)
    {
        return Err(ApiError::http(format!(
            "response body too large: declared {len} bytes (max {MAX_RESPONSE_BODY})"
        )));
    }
    let mut buf: Vec<u8> = Vec::new();
    while let Some(chunk) = response.body.next().await {
        let chunk = chunk.map_err(|e| {
            if e.is_timeout() {
                e
            } else {
                ApiError::http(format!(
                    "error reading response body: {}",
                    transport::failure_text(&e)
                ))
            }
        })?;
        buf.extend_from_slice(&chunk);
        if buf.len() > MAX_RESPONSE_BODY {
            return Err(ApiError::http(format!(
                "response body too large: streamed {} bytes (max {MAX_RESPONSE_BODY})",
                buf.len()
            )));
        }
    }
    Ok(buf.into())
}

/// Maximum error-diagnostic body retained from a non-success response (8 `KiB`).
///
/// Bounds both memory and network traffic when a provider answers a failed
/// request with a large body: the read stops as soon as this many bytes are
/// available, so a misbehaving endpoint cannot make the client materialize a
/// multi-gigabyte error page. The retained prefix is what error messages and
/// logs carry.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
pub(super) const MAX_ERROR_BODY: usize = 8 * 1024;

/// The media a wire carries in a user message.
///
/// Read by [`ensure_carried`] at every entry point, so what a request may
/// hold is stated once per wire rather than left to a converter's match
/// arms, where a part without an arm vanishes silently.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CarriedMedia {
    /// Images and PDF documents: the OpenAI, Anthropic and Gemini wires.
    ///
    /// Every entry point on the three wires passes it, so a user message
    /// may hold either, in part order beside its text.
    ImagesAndDocuments,

    /// Images alone: Bedrock's Anthropic path.
    ///
    /// The path carries a user image through the shared Messages converter
    /// and translates no document, so a document is refused by name there
    /// as on any wire that carries none.
    #[cfg(feature = "bedrock")]
    Images,

    /// Neither images nor documents: Bedrock's Converse path.
    ///
    /// The path has no media translation, so a user message there carries
    /// text and tool results alone.
    None,
}

/// Whether every part of every message can ride this wire.
///
/// Runs at each entry point before any conversion, so a part the wire cannot
/// translate fails the request instead of vanishing from it — the contract
/// every `*_with_options` method keeps. A user message carries text, tool
/// results, and the media `carried` names, in part order — but no media
/// beside a tool call, a shape no engine builds and one the OpenAI wire's
/// tool-call branch would send without the media. An image or a document in
/// any other message is refused on every wire, since no provider accepts one
/// there; so is one on a wire `carried` leaves out. The first part a wire
/// cannot carry, in message order, names the refusal. Every other part is
/// left to its converter — a thinking part rides a user message on the OpenAI
/// wire as replayed reasoning, for one — so this decides media alone.
///
/// # Errors
///
/// [`ApiError::config_validation`] naming the wire, the part, and the role of
/// the message it rides.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(super) fn ensure_carried(
    messages: &[crate::message::Message],
    wire: &str,
    carried: CarriedMedia,
) -> Result<(), ApiError> {
    use crate::message::{MessagePart, Role};
    for message in messages {
        let in_user = matches!(message.role, Role::User);
        let beside_tool_call = message
            .parts
            .iter()
            .any(|part| matches!(part, MessagePart::ToolCall { .. }));
        for part in &message.parts {
            let (kind, rides) = match part {
                MessagePart::Image { .. } => ("image", carried != CarriedMedia::None),
                MessagePart::Document { .. } => {
                    ("document", carried == CarriedMedia::ImagesAndDocuments)
                }
                _ => continue,
            };
            ensure_media(wire, in_user, message.role, rides, kind)?;
            if beside_tool_call {
                return Err(ApiError::config_validation(format!(
                    "the {wire} wire carries no {kind} part beside a tool call; one rides a {} message with one",
                    message.role
                )));
            }
        }
    }
    Ok(())
}

/// Refuse an image or document part that its message, or its wire, cannot
/// carry.
///
/// The role is judged before the wire, so a media part in the wrong message
/// is named for that fault whichever wire was about to refuse it anyway.
///
/// # Errors
///
/// [`ApiError::config_validation`] naming the wire and the part when the part
/// rides a message that is not a user message, or the wire carries none.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
fn ensure_media(
    wire: &str,
    in_user: bool,
    role: crate::message::Role,
    carried: bool,
    kind: &str,
) -> Result<(), ApiError> {
    if !in_user {
        return Err(ApiError::config_validation(format!(
            "the {wire} wire carries {kind} parts in user messages only; one rides a {role} message"
        )));
    }
    if !carried {
        return Err(ApiError::config_validation(format!(
            "the {wire} wire carries no {kind} parts; one rides a {role} message"
        )));
    }
    Ok(())
}

/// Append server-tool entries to a built request body's `tools` array.
///
/// The array is created when the body carried none — a request may carry
/// provider tools and no client tools — and the entries follow the client's,
/// in the order the host gave them, so the Anthropic and Gemini wires, which
/// both read a `tools` array, agree on where a server tool stands. A body
/// that is not an object is left alone, and so is a `tools` value that is
/// present but not an array, which no wire builds: reshaping one would
/// replace whatever the body meant by it.
#[cfg(any(feature = "anthropic", feature = "gemini"))]
pub(super) fn append_provider_tools(body: &mut Value, tools: &[Value]) {
    if tools.is_empty() {
        return;
    }
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let client_tools = obj
        .entry("tools".to_string())
        .or_insert_with(|| Value::Array(Vec::new()));
    let Some(client_tools) = client_tools.as_array_mut() else {
        return;
    };
    client_tools.extend_from_slice(tools);
}

/// Read the diagnostic body of an error response, capped at
/// [`MAX_ERROR_BODY`] bytes, as the raw bytes received.
///
/// Two guards bound the transfer. When `Content-Length` is present and
/// exceeds the cap, the body is refused outright — the response is dropped
/// without reading a single body byte, closing the connection before the
/// server can send the bulk (kernel socket buffers would otherwise let a
/// misbehaving server write far past the cap even after the client stops
/// reading). Otherwise the body is streamed and the read stops as soon as
/// the cap is available, which also bounds chunked responses.
///
/// The bytes are what a host's wire tap sees of a failed exchange, so a
/// body refused outright contributes nothing and a body past the cap
/// contributes exactly its first [`MAX_ERROR_BODY`] bytes. The caller
/// decodes lossily for the error message, so a binary body still yields
/// printable text for logs, and an oversized body yields an empty one —
/// its status alone classifies the error.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
pub(super) async fn read_error_body(response: TransportResponse) -> Vec<u8> {
    let mut response = response;
    if let Some(len) = response.content_length()
        && usize::try_from(len).map_or(true, |n| n > MAX_ERROR_BODY)
    {
        return Vec::new();
    }
    let mut buf: Vec<u8> = Vec::new();
    while buf.len() < MAX_ERROR_BODY
        && let Some(chunk) = response.body.next().await
    {
        match chunk {
            Ok(bytes) => {
                let remaining = MAX_ERROR_BODY.saturating_sub(buf.len());
                buf.extend_from_slice(bytes.get(..remaining).unwrap_or(&bytes));
            }
            Err(_) => break,
        }
    }
    buf
}

/// Classify a non-success HTTP response into the matching [`ApiError`]
/// variant.
///
/// The status alone picks the variant so the classification survives without
/// re-parsing message strings: 401 and 403 are authentication failures
/// ([`ApiError::Auth`], permanent), 429/503/529 are rate limits
/// ([`ApiError::RateLimit`], carrying the parsed `Retry-After` when the
/// server sent one), and everything else stays a status-tagged
/// [`ApiError::Http`]. The body text is preserved in the message for
/// diagnostics, prefixed with the status.
///
/// The `meta` captured from the same response's headers (request id and
/// rate-limit family) rides the error it came from — an all-`None`
/// meta attaches nothing, so a provider that sent no forensics yields the
/// exact error shape it yielded before this existed. Meta is observability
/// only: the variant choice and every predicate
/// ([`is_retryable`](ApiError::is_retryable), [`code`](ApiError::code))
/// read status and message, never meta.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
fn classify_error_response(
    status: u16,
    body: String,
    retry_after: Option<Duration>,
    meta: crate::api::error::ProviderMeta,
) -> ApiError {
    classify_error_response_inner(status, body, retry_after).with_provider_meta(meta)
}

/// The pure status→variant decision, shared by the meta-attaching entry
/// point and the unit pins that exercise the shape without headers.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
fn classify_error_response_inner(
    status: u16,
    body: String,
    retry_after: Option<Duration>,
) -> ApiError {
    match status {
        401 => ApiError::auth_invalid_key(format!("HTTP {status}: {body}")),
        403 => ApiError::auth(format!("HTTP {status}: {body}")),
        429 | 503 | 529 => ApiError::rate_limited(format!("HTTP {status}: {body}"), retry_after),
        _ => ApiError::http_with_status(status, body),
    }
}

/// Total deadline for one metadata or discovery probe request.
///
/// The probes ride the clients' pooled HTTP layer but override its
/// read-idleness timeout with this shorter per-request deadline — a
/// total bound that covers connecting through body completion, so an
/// endpoint that accepts the connection and never answers costs probe
/// seconds, not the conversational timeout's minutes. The metadata
/// probes answer `None` (fail-soft) when it fires; the discovery and
/// liveness probes surface it as a transport-classified
/// [`ApiError::Http`] (no response ever arrived, so the classification
/// says "never answered", never a guessed status).
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(super) const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Build the classified [`ApiError`] for a non-success response.
///
/// The failure half of [`post_json_checked`], extracted so the probe
/// GETs share one classification site: reads the `Retry-After` advice
/// while the response is in hand, captures the response forensics,
/// records the rate-limit slot, logs the wire-failure telemetry, reads
/// the capped diagnostic body, and maps the status through
/// [`classify_error_response`] — in that exact order, identical to
/// what the POST path did inline before the extraction. A probe failure
/// therefore carries the same variant, the same `Retry-After`, and the
/// same [`ProviderMeta`](crate::api::error::ProviderMeta) as a
/// completion failure off the same endpoint.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
async fn response_failure_error(
    response: TransportResponse,
    rate_limit: Option<&RateLimitSlot>,
    exchange: &mut wire::WireTapExchange,
) -> ApiError {
    let status = response.status;
    let retry_after = response
        .header("retry-after")
        .and_then(crate::api::error::parse_retry_after);
    let meta = forensics::capture_provider_meta(&response.headers);
    if let Some(slot) = rate_limit {
        slot.record(&response.headers);
    }
    forensics::log_wire_failure(status, &meta);
    exchange.on_response(status, &response.headers);
    let body = read_error_body(response).await;
    exchange.on_chunk("", &body);
    let body_text = String::from_utf8_lossy(&body).into_owned();
    let error = classify_error_response(status, body_text, retry_after, meta);
    std::mem::take(exchange).fail(error)
}

/// Send one request through the transport and classify what came back.
///
/// The single site every provider request passes through once it is a
/// [`TransportRequest`]: the exchange opens for the host's tap as the
/// request leaves, and a transport-level failure ends it with the error
/// and nothing else. A success records the rate-limit slot, reports the
/// response head, and hands the response back with the exchange still
/// open, for the caller's body read to report. Any other status runs
/// [`response_failure_error`], which reports the head and the diagnostic
/// body itself before failing the exchange — so a tap sees each callback
/// exactly once, in order, and auth, throttle, and server failures keep
/// the variants and the forensics they always carried, whatever carrier
/// served the exchange.
///
/// # Errors
///
/// Returns [`ApiError::http`] when the transport could not reach or read
/// the wire, or the classified variant for any non-success status.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(super) async fn send_checked(
    transport: &dyn HttpTransport,
    request: TransportRequest,
    rate_limit: Option<&RateLimitSlot>,
    wire: &wire::WireSlot,
) -> Result<(TransportResponse, wire::WireTapExchange), ApiError> {
    let mut exchange = wire.begin(&request);
    let response = match transport.send(request).await {
        Ok(response) => response,
        Err(error) => return Err(exchange.fail(error)),
    };
    if response.is_success() {
        if let Some(slot) = rate_limit {
            slot.record(&response.headers);
        }
        exchange.on_response(response.status, &response.headers);
        return Ok((response, exchange));
    }
    Err(response_failure_error(response, rate_limit, &mut exchange).await)
}

/// Send a credentialed GET and hand back a success response, classifying
/// every other outcome through the same path as the POST clients.
///
/// The shared transport for the discovery and liveness surface
/// ([`list_models`](crate::api::ApiClient::list_models),
/// [`ping`](crate::api::ApiClient::ping)): applies `headers` verbatim,
/// caps the request at [`PROBE_TIMEOUT`] (probes must never inherit the
/// conversational timeout), records the rate-limit slot from a
/// successful answer, and on any non-success runs
/// [`response_failure_error`] — auth, throttle, and server failures
/// reach a probe caller with exactly the variants and forensics a
/// completion failure carries. A transport failure (or the deadline
/// firing) maps to [`ApiError::http`] with the wire-failure transport
/// telemetry logged, preserving the "never answered" classification the
/// probe caller must be able to tell from a credential rejection.
///
/// # Errors
///
/// Returns [`ApiError::http`] on transport failure or deadline elapse,
/// or the classified variant for any non-success status.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(super) async fn get_checked(
    transport: &dyn HttpTransport,
    url: &str,
    headers: Vec<Header>,
    rate_limit: Option<&RateLimitSlot>,
    wire: &wire::WireSlot,
) -> Result<(TransportResponse, wire::WireTapExchange), ApiError> {
    let mut request = TransportRequest::get(url, headers);
    request.deadline = Some(PROBE_TIMEOUT);
    send_checked(transport, request, rate_limit, wire).await
}

/// Read the entries array out of an answered listing document.
///
/// The listing surface keeps its two-outcomes rule exact at the parsing
/// edge: an answered body that carries none of the accepted entry-array
/// spellings stated no catalog at all, so it is a failure
/// ([`ApiError::api`], classified [`Other`](crate::api::probe::ProbeClass::Other))
/// rather than an empty success — the empty-catalog answer belongs to an
/// endpoint that served an empty array, not to a document that never
/// spoke of models (the loud-default rule the listing itself ships by).
/// The message names the listing surface, never one route's spelling,
/// because fallback chains read the same document shape from either.
///
/// # Errors
///
/// Returns [`ApiError::api`] when no accepted key holds an array.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) fn listing_entries<'a>(
    value: &'a serde_json::Value,
    keys: &[&str],
    surface: &str,
) -> Result<&'a Vec<serde_json::Value>, ApiError> {
    keys.iter()
        .find_map(|key| value.get(*key).and_then(serde_json::Value::as_array))
        .ok_or_else(|| {
            ApiError::api(format!(
                "{surface}: answered body carries no entries array (expected one of {})",
                keys.join(", ")
            ))
        })
}

/// Send a JSON POST and classify non-success responses into structured
/// [`ApiError`] variants.
///
/// The single HTTP-error construction site shared by the provider clients:
/// it builds the request — `headers` applied, the body serialized once,
/// a JSON content type added when the caller named none — and hands it to
/// the transport through [`send_checked`], which on a non-success status
/// reads the `Retry-After` header while the response is in hand, reads the
/// diagnostic body capped at [`MAX_ERROR_BODY`] bytes, and maps the status
/// via [`classify_error_response`]. Callers therefore get the right
/// variant — auth rejections as [`ApiError::Auth`], rate limits with the
/// server-advised delay as [`ApiError::RateLimit`] — without each provider
/// re-implementing (and drifting on) the same branches. Header values are
/// applied verbatim: callers mark credential headers sensitive
/// ([`Header::sensitive`]) so they are redacted in debug output, never
/// indexed into HTTP/2's header-compression table, and scrubbed by a
/// recorder.
///
/// This is also the single provider-forensics site: every response,
/// success or failure, has its request-id and `x-ratelimit-*` headers read
/// by [`send_checked`] while it is in hand — the diagnostic-body read
/// consumes the response, and these headers are never reachable again. A
/// failure error carries the captured
/// [`ProviderMeta`](crate::api::error::ProviderMeta); when `rate_limit` is
/// given, its slot records the snapshot from every response (cleared when a
/// response reports no family, rearmed for the bounded low-water event).
/// None of it changes what gets returned to the caller. Embedders pass
/// `None` for `rate_limit` — the snapshot accessor is the chat clients'
/// surface — while failures there still capture request-id forensics.
///
/// # Errors
///
/// Returns [`ApiError::http`] when the request fails at the transport level
/// or its body cannot be serialized, or the classified variant for any
/// non-success status.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
pub(super) async fn post_json_checked(
    transport: &dyn HttpTransport,
    url: &str,
    headers: Vec<Header>,
    body: &serde_json::Value,
    rate_limit: Option<&RateLimitSlot>,
    wire: &wire::WireSlot,
) -> Result<(TransportResponse, wire::WireTapExchange), ApiError> {
    let request = TransportRequest::post_json(url, headers, body)
        .map_err(|error| ApiError::http(format!("request body serialization failed: {error}")))?;
    send_checked(transport, request, rate_limit, wire).await
}

/// Shared HTTP-client configuration embedded by every provider builder.
///
/// Holds the timeout, connection-pool, and TCP knobs that are identical
/// across [`OpenAiClient`](crate::provider::OpenAiClient),
/// [`AnthropicClient`](crate::provider::AnthropicClient), and
/// [`GeminiClient`](crate::provider::GeminiClient). Each provider builder
/// embeds this struct and delegates its HTTP-related setters to it, so the
/// pool/TCP documentation and construction logic lives in one place.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
#[derive(Clone)]
pub(super) struct HttpClientConfig {
    /// The HTTP read timeout: the maximum gap between bytes of a response.
    ///
    /// Bounds *idleness*, not total duration — a healthy slow stream (a long
    /// SSE generation that keeps emitting events) runs as long as it keeps
    /// producing bytes, while a server that goes silent is aborted after this
    /// gap. This is deliberately not a total request timeout: a total cap at
    /// the HTTP layer would pre-empt the `StreamHandler`'s per-event and
    /// total-stream deadlines (and the engine's turn timeout), killing any
    /// generation longer than the cap. Defaults to 120 seconds.
    ///
    /// Ignored when an external client is supplied via
    /// [`with_http_client`](Self::with_http_client); configure it on that
    /// client instead.
    timeout: Duration,

    /// The TCP connection establishment timeout (including TLS handshake).
    ///
    /// Separate from the total timeout so a slow-connecting server can be
    /// detected faster than a slow-responding one. Defaults to 10 seconds.
    ///
    /// Ignored when an external client is supplied via
    /// [`with_http_client`](Self::with_http_client).
    connect_timeout: Duration,

    /// A pre-built, shared `reqwest::Client`, if injected via
    /// [`with_http_client`](Self::with_http_client).
    ///
    /// When set, the client's connection pool is shared with every other
    /// provider built from the same handle, and the pool/TCP knobs below
    /// (`pool_*`, `tcp_*`) are ignored — they are only applied when the
    /// builder constructs its own client. Configure timeouts on the injected
    /// client, not here.
    http: Option<reqwest::Client>,

    /// A transport installed with [`with_transport`](Self::with_transport),
    /// the seam's spelling of an injected carrier.
    ///
    /// When set, [`build_transport`](Self::build_transport) hands it back
    /// as the client's carrier whatever `http` holds — a builder that
    /// named both sends through this one — while [`build`](Self::build)
    /// still answers about the `reqwest::Client` alone. The pool/TCP knobs
    /// are ignored, exactly as for an injected client.
    transport: Option<Arc<dyn HttpTransport>>,

    /// Maximum idle connections kept alive per host.
    ///
    /// `None` defers to reqwest's default (unlimited). Set to a small value
    /// (e.g. 1–4) for memory-constrained runners or workloads that make
    /// mostly serial requests to a single host.
    pool_max_idle_per_host: Option<usize>,

    /// How long an idle connection stays in the pool before being closed.
    ///
    /// `None` defers to reqwest's default (90s). Raise for long-idle
    /// interactive workloads to keep TLS sessions warm; lower for tight
    /// batch jobs to free file descriptors sooner.
    pool_idle_timeout: Option<Duration>,

    /// OS-level TCP keepalive interval.
    ///
    /// `None` disables TCP keepalive (reqwest default). Enable (~60s) if
    /// connections are silently dropped after idle periods (e.g. behind
    /// aggressive NATs or load balancers).
    tcp_keepalive: Option<Duration>,

    /// Whether to disable Nagle's algorithm (`TCP_NODELAY`).
    ///
    /// Defaults to `true` — SSE streaming emits many small packets, and
    /// Nagle's algorithm coalesces them, adding latency per delta.
    tcp_nodelay: bool,
}

#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
impl Default for HttpClientConfig {
    fn default() -> Self {
        Self {
            timeout: Duration::from_mins(2),
            connect_timeout: Duration::from_secs(10),
            http: None,
            transport: None,
            pool_max_idle_per_host: None,
            pool_idle_timeout: None,
            tcp_keepalive: None,
            tcp_nodelay: true,
        }
    }
}

#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
impl HttpClientConfig {
    /// Set the read timeout (maximum gap between response bytes).
    ///
    /// Not a total request timeout — long streaming generations are bounded
    /// by the `StreamHandler`'s per-event/total deadlines, not by the HTTP
    /// layer. Ignored when an external client was supplied via
    /// [`with_http_client`](Self::with_http_client).
    #[must_use]
    pub(super) fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set the TCP connection establishment timeout.
    ///
    /// Ignored when an external client was supplied.
    #[must_use]
    pub(super) fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Inject a pre-built, shared `reqwest::Client`.
    ///
    /// When set, the client's connection pool is shared with every other
    /// provider built from the same handle, and the pool/TCP knobs are
    /// ignored. Configure timeouts on the injected client, not here.
    #[must_use]
    pub(super) fn with_http_client(mut self, client: reqwest::Client) -> Self {
        self.http = Some(client);
        self
    }

    /// Install the transport every request of the built client goes through.
    ///
    /// The seam's spelling of [`with_http_client`](Self::with_http_client):
    /// any [`HttpTransport`] — the reqwest carrier, a cassette replayer, a
    /// test double — becomes the client's carrier, and the pool/TCP knobs
    /// are ignored exactly as for an injected client. A builder that names
    /// both sends through the transport.
    #[must_use]
    pub(super) fn with_transport(mut self, transport: Arc<dyn HttpTransport>) -> Self {
        self.transport = Some(transport);
        self
    }

    /// Build the transport every request of the built client goes through.
    ///
    /// A transport installed with [`with_transport`](Self::with_transport)
    /// is handed back as installed. Otherwise the client this
    /// configuration [`builds`](Self::build) — the injected one, or a fresh
    /// one with the configured timeouts and pool knobs — is wrapped in the
    /// reqwest carrier, so a client built without a transport sends exactly
    /// as it did before the seam existed.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] when `reqwest::Client::builder().build()`
    /// fails, exactly as [`build`](Self::build) does.
    pub(super) fn build_transport(mut self) -> Result<Arc<dyn HttpTransport>, ApiError> {
        if let Some(installed) = self.transport.take() {
            return Ok(installed);
        }
        Ok(Arc::new(transport::ReqwestTransport::new(self.build()?)))
    }

    /// Set the maximum idle connections kept alive per host.
    ///
    /// Defaults to reqwest's built-in default (unlimited). Set to a small
    /// value (e.g. 1–4) for memory-constrained runners or workloads that
    /// make mostly serial requests to a single host.
    ///
    /// Ignored when an external client was supplied.
    #[must_use]
    pub(super) fn with_pool_max_idle_per_host(mut self, n: usize) -> Self {
        self.pool_max_idle_per_host = Some(n);
        self
    }

    /// Set how long an idle connection stays in the pool before being closed.
    ///
    /// Defaults to reqwest's built-in default (90s). Raise for long-idle
    /// interactive workloads to keep TLS sessions warm; lower for tight
    /// batch jobs to free file descriptors sooner.
    ///
    /// Ignored when an external client was supplied.
    #[must_use]
    pub(super) fn with_pool_idle_timeout(mut self, d: Duration) -> Self {
        self.pool_idle_timeout = Some(d);
        self
    }

    /// Set the OS-level TCP keepalive interval.
    ///
    /// Defaults to disabled (reqwest default). Enable (~60s) if connections
    /// are silently dropped after idle periods (e.g. behind aggressive NATs
    /// or load balancers).
    ///
    /// Ignored when an external client was supplied.
    #[must_use]
    pub(super) fn with_tcp_keepalive(mut self, d: Duration) -> Self {
        self.tcp_keepalive = Some(d);
        self
    }

    /// Control whether `TCP_NODELAY` is set on connections.
    ///
    /// Defaults to `true` — SSE streaming emits many small packets, and
    /// Nagle's algorithm coalesces them, adding latency per delta. Pass
    /// `false` to re-enable Nagle's algorithm (rarely needed). Ignored when
    /// an external client was supplied.
    #[must_use]
    pub(super) fn with_tcp_nodelay(mut self, enabled: bool) -> Self {
        self.tcp_nodelay = enabled;
        self
    }

    /// Build a `reqwest::Client` from this configuration.
    ///
    /// If an external client was supplied via
    /// [`with_http_client`](Self::with_http_client), it is returned verbatim. Otherwise
    /// a new client is constructed with a connect timeout, a read (idle-gap)
    /// timeout, pool knobs, and `tcp_nodelay(true)`. No total request
    /// timeout is set at this layer: generation-length budgets belong to the
    /// `StreamHandler` and the engine's turn timeout, and a total HTTP cap
    /// would abort healthy long streams.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if `reqwest::Client::builder().build()` fails.
    pub(super) fn build(self) -> Result<reqwest::Client, ApiError> {
        match self.http {
            Some(shared) => Ok(shared),
            None => reqwest::Client::builder()
                .read_timeout(self.timeout)
                .connect_timeout(self.connect_timeout)
                .tcp_nodelay(self.tcp_nodelay)
                .maybe_pool_max_idle_per_host(self.pool_max_idle_per_host)
                .maybe_pool_idle_timeout(self.pool_idle_timeout)
                .maybe_tcp_keepalive(self.tcp_keepalive)
                .build()
                .map_err(|e| ApiError::http(e.to_string())),
        }
    }
}

/// Extension trait for [`reqwest::ClientBuilder`] that accepts `Option<T>`
/// for pool and TCP knobs, no-opping when `None`.
///
/// Used internally by [`HttpClientConfig::build`].
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
trait ClientBuilderExt: Sized {
    /// Apply the pool-size knob when the caller set one.
    ///
    /// A `None` leaves the builder's current value untouched, so the
    /// shared default client is only reconfigured by hosts that asked.
    fn maybe_pool_max_idle_per_host(self, val: Option<usize>) -> Self;

    /// Apply the idle-eviction knob when the caller set one.
    ///
    /// `None` preserves the builder's current timeout.
    fn maybe_pool_idle_timeout(self, val: Option<Duration>) -> Self;

    /// Apply the TCP keepalive knob when the caller set one.
    ///
    /// `None` preserves the builder's current keepalive setting.
    fn maybe_tcp_keepalive(self, val: Option<Duration>) -> Self;
}

#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
impl ClientBuilderExt for reqwest::ClientBuilder {
    fn maybe_pool_max_idle_per_host(self, val: Option<usize>) -> Self {
        match val {
            Some(n) => self.pool_max_idle_per_host(n),
            None => self,
        }
    }

    fn maybe_pool_idle_timeout(self, val: Option<Duration>) -> Self {
        match val {
            Some(d) => self.pool_idle_timeout(Some(d)),
            None => self,
        }
    }

    fn maybe_tcp_keepalive(self, val: Option<Duration>) -> Self {
        match val {
            Some(d) => self.tcp_keepalive(d),
            None => self,
        }
    }
}

#[cfg(feature = "openai")]
pub mod openai;

#[cfg(feature = "anthropic")]
pub mod anthropic;

#[cfg(feature = "gemini")]
pub mod gemini;

#[cfg(feature = "grammar")]
pub mod grammar;

/// Real embedding backends for the `vector` module's
/// [`EmbeddingProvider`](crate::memory::vector::EmbeddingProvider).
///
/// Compiled when the vector primitives and at least the OpenAI provider
/// surface are both on — the embedders exist to feed a
/// `VectorMemoryStore`,
/// so a provider-only build (no `vector_index`) does not pay for them.
#[cfg(all(feature = "vector_index", feature = "openai"))]
pub mod embeddings;
#[cfg(not(feature = "wire-tap"))]
mod wire;
#[cfg(feature = "wire-tap")]
pub mod wire;
#[cfg(feature = "wire-tap")]
pub use wire::{
    REDACTED_HEADERS, REDACTED_QUERY_PARAMETERS, REDACTED_QUERY_VALUE, WireChunk, WireExchange,
    WireExchangeId, WireHeader, WireOutcome, WireRequestHead, WireResponseHead, WireTap,
};

#[cfg(feature = "openai")]
pub use openai::OpenAiClient;
#[cfg(feature = "openai")]
pub use openai::OpenAiClientBuilder;

#[cfg(all(feature = "vector_index", feature = "ollama"))]
pub use embeddings::OllamaEmbedder;
#[cfg(all(feature = "vector_index", feature = "openai"))]
pub use embeddings::OpenAiEmbedder;

#[cfg(feature = "anthropic")]
pub use anthropic::AnthropicClient;
#[cfg(feature = "anthropic")]
pub use anthropic::AnthropicClientBuilder;

#[cfg(feature = "gemini")]
pub use gemini::GeminiClient;

#[cfg(feature = "grammar")]
pub use grammar::{JsonSchemaGrammar, ToolGrammarProvider};

/// Local Ollama server's OpenAI-compatible endpoint.
///
/// The profile constructors seed it; an `OLLAMA_BASE_URL` variable
/// overrides it for remote hosts.
#[cfg(feature = "ollama")]
const OLLAMA_BASE_URL: &str = "http://localhost:11434/v1";

/// A self-hosted OpenAI-compatible server's default endpoint.
///
/// llama.cpp's server listens here by default; a `SELF_HOSTED_BASE_URL`
/// variable repoints the preset at vLLM, LM Studio, or any other
/// deployment.
#[cfg(feature = "self_hosted")]
const SELF_HOSTED_BASE_URL: &str = "http://localhost:8080/v1";

/// The key a self-hosted request carries when the caller configures
/// none.
///
/// The `Authorization` header rides every OpenAI-wire request, so
/// something must fill it; self-hosted servers ignore the content.
/// The preset sends this and nothing else — an ambient credential for
/// another host (an exported `OPENAI_API_KEY`) must never ride to an
/// endpoint the user points the preset at — while the shipped
/// [`self_hosted`] constructor keeps honoring `OPENAI_API_KEY` as it
/// has since 0.4.1.
///
/// [`self_hosted`]: self_hosted()
#[cfg(feature = "openai")]
const SELF_HOSTED_PLACEHOLDER_KEY: &str = "self-hosted";

/// `DeepSeek`'s OpenAI-compatible API endpoint.
///
/// Seeded by the `DeepSeek` profile constructors; the base URL is fixed
/// by the provider.
#[cfg(feature = "deepseek")]
const DEEPSEEK_BASE_URL: &str = "https://api.deepseek.com/v1";

/// Model served by the `DeepSeek` profile when none is configured.
///
/// The general-purpose chat model; a `DEEPSEEK_MODEL` variable or
/// [`with_model`](OpenAiClientBuilder::with_model) overrides it.
#[cfg(feature = "deepseek")]
const DEEPSEEK_DEFAULT_MODEL: &str = "deepseek-chat";

/// `xAI`'s OpenAI-compatible API endpoint.
///
/// Seeded by the `Grok` profile constructors; the base URL is fixed by
/// the provider.
#[cfg(feature = "grok")]
const GROK_BASE_URL: &str = "https://api.x.ai/v1";

/// Model served by the `Grok` profile when none is configured.
///
/// An `XAI_MODEL` (or `GROK_MODEL`) variable or
/// [`with_model`](OpenAiClientBuilder::with_model) overrides it.
#[cfg(feature = "grok")]
const GROK_DEFAULT_MODEL: &str = "grok-beta";

#[cfg(feature = "bedrock")]
pub mod bedrock;

#[cfg(feature = "bedrock")]
pub use bedrock::BedrockClient;

/// `Z.AI`'s Anthropic-compatible API endpoint.
///
/// Seeded by the `Z.AI` profile constructors; the base URL is fixed by
/// the provider.
#[cfg(feature = "zai")]
const ZAI_BASE_URL: &str = "https://api.z.ai/api/anthropic";

/// Model served by the `Z.AI` profile when none is configured.
///
/// A `ZAI_MODEL` variable or [`with_model`](AnthropicClientBuilder::with_model)
/// overrides it.
#[cfg(feature = "zai")]
const ZAI_DEFAULT_MODEL: &str = "glm-4.7";

/// `Moonshot`'s OpenAI-compatible API endpoint.
///
/// Seeded by the `Moonshot` profile constructors; the base URL is fixed
/// by the provider.
#[cfg(feature = "moonshot")]
const MOONSHOT_BASE_URL: &str = "https://api.moonshot.ai/v1";

/// Model served by the `Moonshot` profile when none is configured.
///
/// A `MOONSHOT_MODEL` variable or [`with_model`](OpenAiClientBuilder::with_model)
/// overrides it.
#[cfg(feature = "moonshot")]
const MOONSHOT_DEFAULT_MODEL: &str = "kimi-k3";

/// Read an environment variable or return a default.
///
/// Profile constructors use this for endpoints, models, and placeholder
/// credentials a host may override by environment without touching
/// code — required credentials without a placeholder belong to
/// [`env_key`] instead.
#[cfg(any(
    feature = "ollama",
    feature = "deepseek",
    feature = "grok",
    feature = "zai",
    feature = "openai",
    feature = "azure",
    feature = "moonshot"
))]
fn env_or_default(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.into())
}

/// The [`self_hosted`] constructor's key rule — `OPENAI_API_KEY` when
/// set, else the placeholder.
///
/// No API key is required for self-hosted use: the server ignores the
/// header, and the placeholder exists only because the
/// `Authorization` header rides every request — it need only be
/// present for the wire. Callers behind a gateway that checks one pass
/// a real key instead. The [`self_hosted_builder`] preset deliberately
/// does not consult this rule: an exported `OPENAI_API_KEY` is a
/// credential for another host, and the preset sends the placeholder
/// alone — ambient credentials never ride to arbitrary endpoints.
///
/// [`self_hosted`]: self_hosted()
/// [`self_hosted_builder`]: self_hosted_builder()
#[cfg(feature = "openai")]
fn self_hosted_key() -> String {
    env_or_default("OPENAI_API_KEY", SELF_HOSTED_PLACEHOLDER_KEY)
}

/// Read a primary env var, falling back to a secondary if unset.
///
/// Returns `None` only when neither variable is set; providers use
/// this for key aliases (e.g. `XAI_API_KEY` or `GROK_API_KEY`).
#[cfg(any(
    feature = "deepseek",
    feature = "grok",
    feature = "zai",
    feature = "azure",
    feature = "moonshot"
))]
fn env_or_fallback(primary: &str, fallback: &str) -> Option<String> {
    std::env::var(primary)
        .or_else(|_| std::env::var(fallback))
        .ok()
}

/// Read a credential environment variable, falling back to an alias.
///
/// The provider-profile builders use this to seed a client's API key:
/// `None` means neither the variable nor its alias is set, and the
/// builder's `build` reports the failure naming the primary variable.
#[cfg(any(
    feature = "deepseek",
    feature = "grok",
    feature = "zai",
    feature = "azure",
    feature = "moonshot"
))]
fn env_key(primary: &str, alias: Option<&str>) -> Option<String> {
    match alias {
        Some(alias) => env_or_fallback(primary, alias),
        None => std::env::var(primary).ok(),
    }
}

/// Error-reporting state for the facts a provider-profile builder seeds.
///
/// The profile builders resolve provider facts from the environment into
/// a client builder's plain fields; this struct carries the residue
/// needed to report a bad fact accurately at
/// [`build`](OpenAiClientBuilder::build) time: the credential variable a
/// seeded key came from, a fatal seed problem raised ahead of the
/// credential check, and the error for a required seeded model that was
/// absent. An explicit
/// [`with_api_key`](OpenAiClientBuilder::with_api_key) or
/// [`with_model`](OpenAiClientBuilder::with_model) supersedes the
/// corresponding entry, while the fatal seed problem is unconditional.
#[cfg(any(feature = "openai", feature = "anthropic"))]
#[derive(Default)]
struct ProfileSeed {
    /// The credential environment variable a seeded key was read from.
    ///
    /// When the seeded key is absent and no explicit key was set, the
    /// build's auth error names this variable (e.g. `MOONSHOT_API_KEY`)
    /// instead of the generic message. Cleared by
    /// [`with_api_key`](OpenAiClientBuilder::with_api_key), whose value
    /// supersedes the seed.
    key_env_name: Option<&'static str>,

    /// The error for a fatal seed problem, raised before the credential
    /// check.
    ///
    /// Carries the exact [`ApiError`] a profile builder wants reported —
    /// today, Azure's resource-name validation — so the build reproduces
    /// the constructor's variant, message, and position in the error
    /// order. Never cleared: an invalid seeded fact fails the build
    /// regardless of any override.
    #[cfg(feature = "openai")]
    seed_error: Option<ApiError>,

    /// The error for a required seeded model that was absent.
    ///
    /// Set when a profile's model variable is unset and the profile has
    /// no pinned default (Azure's deployment name); the build raises it
    /// after the credential check, matching the constructor's error
    /// order. Cleared by
    /// [`with_model`](OpenAiClientBuilder::with_model), whose value
    /// supersedes the seed.
    #[cfg(feature = "openai")]
    missing_model_error: Option<ApiError>,
}

#[cfg(any(feature = "openai", feature = "anthropic"))]
impl ProfileSeed {
    /// Record the credential variable a seeded key was read from.
    ///
    /// Profile builders call this after resolving the key from the
    /// environment, whether or not the variable was set: the name is
    /// what the build's missing-key error should cite.
    #[cfg(any(
        feature = "deepseek",
        feature = "grok",
        feature = "azure",
        feature = "moonshot",
        feature = "zai"
    ))]
    fn seed_key(&mut self, missing_env: &'static str) {
        self.key_env_name = Some(missing_env);
    }

    /// Record a fatal seed problem to raise before the credential check.
    ///
    /// The build returns the carried [`ApiError`] verbatim, so the
    /// constructor's variant and message survive the deferred check.
    #[cfg(feature = "azure")]
    fn reject_seed(&mut self, error: ApiError) {
        self.seed_error = Some(error);
    }

    /// Record the error for a required seeded model that was absent.
    ///
    /// The build raises the carried [`ApiError`] only if no explicit
    /// model was supplied in the meantime:
    /// [`with_model`](OpenAiClientBuilder::with_model) clears the entry
    /// when it sets a value.
    #[cfg(feature = "azure")]
    fn require_model(&mut self, error: ApiError) {
        self.missing_model_error = Some(error);
    }
}

/// Separate inline `Role::System` messages from the rest of the history and
/// fold their text into a single system string.
///
/// Providers that reject an inline system role accept system content only as a
/// top-level request field. This helper pulls every system message out of
/// `messages`, concatenates their text parts (newline-separated), and merges
/// the result with an optional caller-supplied system prompt.
#[cfg(any(feature = "anthropic", feature = "gemini"))]
fn fold_system_messages<'a>(
    messages: &'a [crate::message::Message],
    system: Option<&str>,
) -> (Vec<&'a crate::message::Message>, Option<String>) {
    let mut folded = String::new();
    let non_system: Vec<&crate::message::Message> = messages
        .iter()
        .filter(|m| {
            if matches!(m.role, Role::System) {
                for part in &m.parts {
                    if let MessagePart::Text { text } = part {
                        if !folded.is_empty() {
                            folded.push('\n');
                        }
                        folded.push_str(text);
                    }
                }
                false
            } else {
                true
            }
        })
        .collect();
    let effective = match (system, folded.is_empty()) {
        (Some(s), false) => Some(format!("{s}\n{folded}")),
        (Some(s), true) => Some(s.to_string()),
        (None, false) => Some(folded),
        (None, true) => None,
    };
    (non_system, effective)
}

/// Builder for an Ollama client with the provider's facts pre-seeded.
///
/// Seeds the endpoint (`OLLAMA_BASE_URL`, defaulting to
/// `http://localhost:11434/v1`), the API key (`OLLAMA_API_KEY`, defaulting
/// to the `ollama` placeholder local servers accept), and disables
/// `stream_options.include_usage` for servers that reject it — the same
/// facts [`ollama`] applies. Works for both a local server (no
/// configuration) and Ollama Cloud (environment variables or explicit
/// overrides). Apply [`with_base_url`](OpenAiClientBuilder::with_base_url)
/// or [`with_api_key`](OpenAiClientBuilder::with_api_key) before
/// [`build`](OpenAiClientBuilder::build) to override a seed — an explicit
/// value wins over the environment — and use the HTTP knobs such as
/// [`with_timeout`](OpenAiClientBuilder::with_timeout) to configure what
/// the seed does not touch. Configuration-driven hosts keep their own
/// precedence without re-encoding provider facts.
///
/// # Example
///
/// ```
/// use loopctl::provider;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let config_base_url = Some("http://10.0.0.8:11434/v1".to_string());
/// let mut builder = provider::ollama_builder("llama3");
/// if let Some(url) = config_base_url {
///     builder = builder.with_base_url(url);
/// }
/// let client = builder.with_timeout(std::time::Duration::from_secs(30)).build()?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "ollama")]
#[must_use]
pub fn ollama_builder(model: &str) -> OpenAiClientBuilder {
    OpenAiClient::builder()
        .with_api_key(env_or_default("OLLAMA_API_KEY", "ollama"))
        .with_base_url(env_or_default("OLLAMA_BASE_URL", OLLAMA_BASE_URL))
        .with_model(model)
        .with_stream_usage(false)
}

/// Builder for an OpenAI-compatible client pointed at a self-hosted
/// server.
///
/// One preset for the bring-your-own-server deployments — llama.cpp,
/// vLLM, LM Studio, NVIDIA NIM, and any other endpoint that speaks the
/// OpenAI chat-completions wire. Seeds:
/// - base URL `http://localhost:8080/v1` (llama.cpp's default port);
///   `SELF_HOSTED_BASE_URL` overrides it, as does
///   [`with_base_url`](OpenAiClientBuilder::with_base_url).
/// - An API key the server does not require — the placeholder
///   `"self-hosted"`, always. The preset reads no key from the
///   environment: an exported `OPENAI_API_KEY` is a credential for
///   another host, and it never rides to a self-hosted endpoint by
///   accident. Pass a real key through
///   [`with_api_key`](OpenAiClientBuilder::with_api_key) only when a
///   gateway in front of the server checks one.
/// - `stream_usage(false)` — self-hosted servers reject the
///   `stream_options.include_usage` parameter more often than they
///   honor it (see [`with_stream_usage`](OpenAiClientBuilder::with_stream_usage));
///   flip it back on for a server that reports usage.
///
/// # Example
///
/// ```
/// use loopctl::provider;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let client = provider::self_hosted_builder("qwen3-coder-30b")
///     .with_base_url("http://gpu-box:8000/v1")
///     .with_timeout(std::time::Duration::from_secs(120))
///     .build()?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "self_hosted")]
#[must_use]
pub fn self_hosted_builder(model: &str) -> OpenAiClientBuilder {
    OpenAiClient::builder()
        .with_api_key(SELF_HOSTED_PLACEHOLDER_KEY)
        .with_base_url(env_or_default("SELF_HOSTED_BASE_URL", SELF_HOSTED_BASE_URL))
        .with_model(model)
        .with_stream_usage(false)
}

/// Ollama client — an [`OpenAiClient`] pointed at an Ollama server.
///
/// Works with both local Ollama (`http://localhost:11434/v1`, no API key
/// needed) and Ollama Cloud (`https://api.ollama.com/v1`, requires
/// `OLLAMA_API_KEY`).
///
/// Reads:
/// - `OLLAMA_API_KEY` — optional for local, required for cloud.
/// - `OLLAMA_BASE_URL` — optional, defaults to `http://localhost:11434/v1`.
///   Set to `https://api.ollama.com/v1` for Ollama Cloud.
///
/// # Example
///
/// ```rust,ignore
/// // ignore — constructing the client reads its credential from the environment
/// use loopctl::provider;
///
/// // Local:
/// let client = provider::ollama("llama3")?;
///
/// // Cloud (set OLLAMA_API_KEY and OLLAMA_BASE_URL):
/// let client = provider::ollama("llama3")?;
/// ```
///
/// # Errors
///
/// Returns [`ApiError`] if the HTTP client cannot be built.
#[cfg(feature = "ollama")]
pub fn ollama(model: &str) -> Result<OpenAiClient, ApiError> {
    ollama_builder(model).build()
}

/// Builder for a `DeepSeek` client with the provider's facts pre-seeded.
///
/// Seeds the endpoint (`https://api.deepseek.com/v1`), the default model
/// (`deepseek-chat`, overridable via `DEEPSEEK_MODEL`), and the API key
/// from `DEEPSEEK_API_KEY` — the same facts [`deepseek`] applies. Apply
/// [`with_api_key`](OpenAiClientBuilder::with_api_key) or
/// [`with_model`](OpenAiClientBuilder::with_model) before
/// [`build`](OpenAiClientBuilder::build) to override a seed — an explicit
/// value wins over the seeded environment — and use the HTTP knobs such
/// as [`with_timeout`](OpenAiClientBuilder::with_timeout) to configure
/// what the seed does not touch. When neither a seed nor an
/// explicit key is present, [`build`](OpenAiClientBuilder::build) fails
/// naming `DEEPSEEK_API_KEY`.
///
/// # Example
///
/// ```
/// use loopctl::provider;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let config_api_key = Some("sk-...");
/// let mut builder = provider::deepseek_builder();
/// if let Some(key) = config_api_key {
///     builder = builder.with_api_key(key);
/// }
/// let client = builder.build()?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "deepseek")]
#[must_use]
pub fn deepseek_builder() -> OpenAiClientBuilder {
    OpenAiClient::builder()
        .with_key_seed(env_key("DEEPSEEK_API_KEY", None), "DEEPSEEK_API_KEY")
        .with_base_url(DEEPSEEK_BASE_URL)
        .with_model(env_or_default("DEEPSEEK_MODEL", DEEPSEEK_DEFAULT_MODEL))
}

/// `DeepSeek` client — an [`OpenAiClient`] pointed at the `DeepSeek` API.
///
/// Reads `DEEPSEEK_API_KEY` (required) and optionally `DEEPSEEK_MODEL`
/// (defaults to `deepseek-chat`).
///
/// # Example
///
/// ```rust,ignore
/// // ignore — constructing the client reads its credential from the environment
/// use loopctl::provider;
///
/// let client = provider::deepseek()?;
/// ```
///
/// # Errors
///
/// Returns [`ApiError`] if no API key is found.
#[cfg(feature = "deepseek")]
pub fn deepseek() -> Result<OpenAiClient, ApiError> {
    deepseek_builder().build()
}

/// Builder for an Azure OpenAI client with the provider's facts pre-seeded.
///
/// Seeds the v1 endpoint (`https://{resource}.openai.azure.com/openai/v1`)
/// and the API key from `AZURE_OPENAI_API_KEY` — the same facts [`azure`]
/// applies. Azure has no default model: call
/// [`with_model`](OpenAiClientBuilder::with_model) with the deployment
/// name before [`build`](OpenAiClientBuilder::build). An explicit key or
/// model passed to the builder wins over the seeded environment, so
/// configuration-driven hosts keep their own precedence without
/// re-encoding provider facts; the HTTP knobs configure what the seed
/// does not touch.
///
/// Bad seeded facts are reported by
/// [`build`](OpenAiClientBuilder::build), in the order the [`azure`]
/// constructor has always reported them: an invalid resource name
/// (Azure's account-name rule) first, then a missing credential naming
/// `AZURE_OPENAI_API_KEY`, then a missing deployment naming
/// `AZURE_OPENAI_MODEL`.
///
/// # Example
///
/// ```
/// use loopctl::provider;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let config_api_key = Some("sk-...");
/// let config_deployment = "my-deployment";
/// let mut builder = provider::azure_builder("my-resource");
/// builder = builder.with_model(config_deployment);
/// if let Some(key) = config_api_key {
///     builder = builder.with_api_key(key);
/// }
/// let client = builder.build()?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "azure")]
#[must_use]
pub fn azure_builder(resource: impl AsRef<str>) -> OpenAiClientBuilder {
    let resource = resource.as_ref();
    let seed_error = validate_azure_resource(resource).err();
    OpenAiClient::builder()
        .with_key_seed(
            env_key("AZURE_OPENAI_API_KEY", None),
            "AZURE_OPENAI_API_KEY",
        )
        .with_base_url(format!("https://{resource}.openai.azure.com/openai/v1"))
        .with_seed_error(seed_error)
        .with_required_model_seed(
            std::env::var("AZURE_OPENAI_MODEL").ok(),
            ApiError::config(
                "azure: AZURE_OPENAI_MODEL is missing — set it to the deployment \
                 name configured in your Azure OpenAI resource",
            ),
        )
}

/// Enforce Azure's account-name rule for a resource name.
///
/// The name must be 2–64 characters of alphanumerics and hyphens,
/// starting and ending with an alphanumeric.
///
/// # Errors
///
/// Returns [`ApiError::config_validation`] with the same message the
/// [`azure`] constructor has always reported.
#[cfg(feature = "azure")]
fn validate_azure_resource(resource: &str) -> Result<(), ApiError> {
    let chars_ok = resource
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-');
    let edges_ok = resource
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric())
        && resource
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric());
    if !(2..=64).contains(&resource.chars().count()) || !chars_ok || !edges_ok {
        return Err(ApiError::config_validation(format!(
            "azure: resource name {resource:?} must be 2–64 characters of \
             alphanumerics and hyphens, starting and ending with an alphanumeric"
        )));
    }
    Ok(())
}

/// Azure OpenAI client — an [`OpenAiClient`] pointed at the resource's
/// v1 API.
///
/// The v1 surface (`https://{resource}.openai.azure.com/openai/v1`)
/// speaks the OpenAI wire format with standard Bearer auth. The
/// resource name must be 2–64 characters of alphanumerics and hyphens,
/// starting and ending with an alphanumeric (Azure's account-name
/// rule). Reads `AZURE_OPENAI_API_KEY` (required) and
/// `AZURE_OPENAI_MODEL` (required — set it to the deployment name
/// configured in the Azure OpenAI resource; on the v1 surface the
/// model name identifies the deployment). The legacy deployment-URL
/// scheme is not supported.
///
/// # Example
///
/// ```rust,ignore
/// // ignore — constructing the client reads its credential from the environment
/// use loopctl::provider;
///
/// let client = provider::azure("my-resource")?;
/// ```
///
/// # Errors
///
/// Returns [`ApiError`] if no API key is found, the resource name is
/// invalid, or `AZURE_OPENAI_MODEL` is not set.
#[cfg(feature = "azure")]
pub fn azure(resource: impl AsRef<str>) -> Result<OpenAiClient, ApiError> {
    azure_builder(resource).build()
}

/// Builder for a Moonshot AI (Kimi) client with the provider's facts
/// pre-seeded.
///
/// Seeds the endpoint (`https://api.moonshot.ai/v1`), the default model
/// (`kimi-k3`, overridable via `MOONSHOT_MODEL`), and the
/// API key from `MOONSHOT_API_KEY` — the same facts [`moonshot`]
/// applies. Apply [`with_api_key`](OpenAiClientBuilder::with_api_key) or
/// [`with_model`](OpenAiClientBuilder::with_model) before
/// [`build`](OpenAiClientBuilder::build) to override a seed — an explicit
/// value wins over the seeded environment — and use the HTTP knobs such
/// as [`with_timeout`](OpenAiClientBuilder::with_timeout) to configure
/// what the seed does not touch. When neither a seed nor an
/// explicit key is present, [`build`](OpenAiClientBuilder::build) fails
/// naming `MOONSHOT_API_KEY`.
///
/// # Example
///
/// ```
/// use loopctl::provider;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let config_timeout = std::time::Duration::from_secs(30);
/// let client = provider::moonshot_builder()
///     .with_api_key("sk-...")
///     .with_model("my-model")
///     .with_timeout(config_timeout)
///     .build()?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "moonshot")]
#[must_use]
pub fn moonshot_builder() -> OpenAiClientBuilder {
    OpenAiClient::builder()
        .with_key_seed(env_key("MOONSHOT_API_KEY", None), "MOONSHOT_API_KEY")
        .with_base_url(MOONSHOT_BASE_URL)
        .with_model(env_or_default("MOONSHOT_MODEL", MOONSHOT_DEFAULT_MODEL))
}

/// Moonshot AI (Kimi) client — an [`OpenAiClient`] pointed at the
/// Moonshot API.
///
/// Reads `MOONSHOT_API_KEY` (required) and optionally `MOONSHOT_MODEL`
/// (defaults to `kimi-k3`).
///
/// # Example
///
/// ```rust,ignore
/// // ignore — constructing the client reads its credential from the environment
/// use loopctl::provider;
///
/// let client = provider::moonshot()?;
/// ```
///
/// # Errors
///
/// Returns [`ApiError`] if no API key is found.
#[cfg(feature = "moonshot")]
pub fn moonshot() -> Result<OpenAiClient, ApiError> {
    moonshot_builder().build()
}

/// Builder for a `Grok` (xAI) client with the provider's facts pre-seeded.
///
/// Seeds the endpoint (`https://api.x.ai/v1`), the default model
/// (`grok-beta`, overridable via `XAI_MODEL` or `GROK_MODEL`), and the
/// API key from `XAI_API_KEY` (falling back to `GROK_API_KEY`) — the
/// same facts [`grok`] applies. Apply
/// [`with_api_key`](OpenAiClientBuilder::with_api_key) or
/// [`with_model`](OpenAiClientBuilder::with_model) before
/// [`build`](OpenAiClientBuilder::build) to override a seed — an explicit
/// value wins over the seeded environment — and use the HTTP knobs such
/// as [`with_timeout`](OpenAiClientBuilder::with_timeout) to configure
/// what the seed does not touch. When neither a seed nor an
/// explicit key is present, [`build`](OpenAiClientBuilder::build) fails
/// naming `XAI_API_KEY`.
///
/// # Example
///
/// ```
/// use loopctl::provider;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let client = provider::grok_builder()
///     .with_api_key("sk-...")
///     .with_timeout(std::time::Duration::from_secs(30))
///     .build()?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "grok")]
#[must_use]
pub fn grok_builder() -> OpenAiClientBuilder {
    OpenAiClient::builder()
        .with_key_seed(env_key("XAI_API_KEY", Some("GROK_API_KEY")), "XAI_API_KEY")
        .with_base_url(GROK_BASE_URL)
        .with_model(
            env_or_fallback("XAI_MODEL", "GROK_MODEL").unwrap_or_else(|| GROK_DEFAULT_MODEL.into()),
        )
}

/// `Grok` (xAI) client — an [`OpenAiClient`] pointed at the xAI API.
///
/// Reads `XAI_API_KEY` (or `GROK_API_KEY`) (required) and optionally
/// `GROK_MODEL` (defaults to `grok-beta`).
///
/// # Example
///
/// ```rust,ignore
/// // ignore — constructing the client reads its credential from the environment
/// use loopctl::provider;
///
/// let client = provider::grok()?;
/// ```
///
/// # Errors
///
/// Returns [`ApiError`] if no API key is found.
#[cfg(feature = "grok")]
pub fn grok() -> Result<OpenAiClient, ApiError> {
    grok_builder().build()
}

/// Builder for a `Z.ai` (`ZhipuAI` / `BigModel`) client with the
/// provider's facts pre-seeded.
///
/// Seeds the Anthropic-compatible endpoint
/// (`https://api.z.ai/api/anthropic`), the default model (`glm-4.7`,
/// overridable via `ZAI_MODEL`), and the API key from `ZAI_API_KEY`
/// (falling back to `ZHIPUAI_API_KEY`) — the same facts [`zai`]
/// applies. Apply [`with_api_key`](AnthropicClientBuilder::with_api_key)
/// or [`with_model`](AnthropicClientBuilder::with_model) before
/// [`build`](AnthropicClientBuilder::build) to override a seed — an
/// explicit value wins over the seeded environment — and use the HTTP
/// knobs such as [`with_timeout`](AnthropicClientBuilder::with_timeout)
/// to configure what the seed does not touch. When neither a seed
/// nor an explicit key is present,
/// [`build`](AnthropicClientBuilder::build) fails naming `ZAI_API_KEY`.
///
/// # Example
///
/// ```
/// use loopctl::provider;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let client = provider::zai_builder()
///     .with_api_key("sk-...")
///     .with_timeout(std::time::Duration::from_secs(30))
///     .build()?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "zai")]
#[must_use]
pub fn zai_builder() -> AnthropicClientBuilder {
    AnthropicClient::builder()
        .with_key_seed(
            env_key("ZAI_API_KEY", Some("ZHIPUAI_API_KEY")),
            "ZAI_API_KEY",
        )
        .with_base_url(ZAI_BASE_URL)
        .with_model(env_or_default("ZAI_MODEL", ZAI_DEFAULT_MODEL))
}

/// `Z.ai` (`ZhipuAI` / `BigModel`) client — an [`AnthropicClient`] pointed
/// at the `Z.ai` Anthropic-compatible API.
///
/// `Z.ai` exposes an Anthropic Messages-compatible API at
/// `https://api.z.ai/api/anthropic`.
///
/// Reads `ZAI_API_KEY` (or `ZHIPUAI_API_KEY`) (required) and optionally
/// `ZAI_MODEL` (defaults to `glm-4.7`).
///
/// # Example
///
/// ```rust,ignore
/// // ignore — constructing the client reads its credential from the environment
/// use loopctl::provider;
///
/// let client = provider::zai()?;
/// ```
///
/// # Errors
///
/// Returns [`ApiError`] if no API key is found.
#[cfg(feature = "zai")]
pub fn zai() -> Result<AnthropicClient, ApiError> {
    zai_builder().build()
}

/// Self-hosted client — an [`OpenAiClient`] pointed at any custom endpoint.
///
/// Use this for `vLLM`, `LM Studio`, `text-generation-inference`, or any
/// other server that exposes an OpenAI-compatible API.
///
/// A self-hosted server requires no API key: with `OPENAI_API_KEY`
/// unset the client sends the placeholder `"self-hosted"`, which the
/// server ignores — the header is wire furniture. For a gateway that
/// does check one, set `OPENAI_API_KEY` or pass a real key through
/// [`OpenAiClient::builder`] directly.
///
/// # Example
///
/// ```
/// use loopctl::provider;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let client = provider::self_hosted("http://localhost:8080/v1", "my-model")?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`ApiError`] if the HTTP client cannot be built.
#[cfg(feature = "openai")]
pub fn self_hosted(base_url: &str, model: &str) -> Result<OpenAiClient, ApiError> {
    let api_key = self_hosted_key();

    OpenAiClient::builder()
        .with_api_key(api_key)
        .with_base_url(base_url)
        .with_model(model)
        .build()
}

#[cfg(test)]
mod tests {
    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    use super::*;

    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    #[test]
    fn append_provider_tools_leaves_a_non_array_tools_value_alone() {
        let mut reshaped = serde_json::json!({ "tools": "the host's own string" });
        super::append_provider_tools(&mut reshaped, &[serde_json::json!({"type": "web_search"})]);
        assert_eq!(
            reshaped,
            serde_json::json!({ "tools": "the host's own string" }),
            "a tools value that is not an array is left as the body meant it"
        );

        let mut absent = serde_json::json!({ "model": "claude-3" });
        super::append_provider_tools(&mut absent, &[serde_json::json!({"type": "web_search"})]);
        assert_eq!(
            absent["tools"],
            serde_json::json!([{"type": "web_search"}]),
            "an absent array is created for the server tools"
        );

        let mut existing = serde_json::json!({ "tools": [{"name": "echo"}] });
        super::append_provider_tools(&mut existing, &[serde_json::json!({"type": "web_search"})]);
        assert_eq!(
            existing["tools"],
            serde_json::json!([{"name": "echo"}, {"type": "web_search"}]),
            "and a client tool keeps its place ahead of them"
        );

        let mut untouched = serde_json::json!({ "model": "claude-3" });
        super::append_provider_tools(&mut untouched, &[]);
        assert_eq!(
            untouched,
            serde_json::json!({ "model": "claude-3" }),
            "no definitions change nothing"
        );

        let mut scalar = serde_json::json!("not a body");
        super::append_provider_tools(&mut scalar, &[serde_json::json!({"type": "web_search"})]);
        assert_eq!(
            scalar,
            serde_json::json!("not a body"),
            "a body that is no object is left alone"
        );
    }

    #[cfg(feature = "testing")]
    use crate::testing::EnvGuard;

    #[cfg(any(feature = "openai", feature = "anthropic"))]
    #[test]
    fn replay_reasoning_tail_keeps_exactly_the_last_32_768_chars() {
        let at_cap = "a".repeat(32_768);
        assert_eq!(
            replay_reasoning_tail(&at_cap),
            at_cap,
            "a trace at the cap passes through whole"
        );

        let over_cap = format!("{}{}", 'b', "c".repeat(32_768));
        let tail = replay_reasoning_tail(&over_cap);
        assert_eq!(
            tail.chars().count(),
            32_768,
            "a trace one char over the cap drops exactly its head: {tail}"
        );
        assert!(
            tail.starts_with('c') && !tail.starts_with('b'),
            "the head is dropped, the tail kept"
        );

        let multibyte_at_cap = format!("{}{}", "é".repeat(16_385), "x".repeat(16_383));
        assert_eq!(
            replay_reasoning_tail(&multibyte_at_cap),
            multibyte_at_cap,
            "the cap counts chars, not bytes — a 49 153-byte trace of 32 768 chars stays whole"
        );

        let multibyte_over = format!("{}{}", "é".repeat(16_386), "x".repeat(16_383));
        let tail = replay_reasoning_tail(&multibyte_over);
        assert_eq!(
            tail.chars().count(),
            32_768,
            "a one-char overflow drops one whole multi-byte char, never half of one"
        );
        assert!(
            tail.starts_with('é'),
            "the surviving head is a complete character"
        );
    }

    #[cfg(all(feature = "azure", feature = "testing"))]
    #[test]
    fn azure_rejects_invalid_resource_names() {
        let too_long = "r".repeat(65);
        let bads = [
            "",
            "a",
            "under_score",
            "sp ace",
            "res.name",
            "-lead",
            "trail-",
            too_long.as_str(),
        ];
        for bad in bads {
            let Err(err) = azure(bad) else {
                panic!("validation runs before any env access: {bad:?} accepted");
            };
            assert!(err.to_string().contains("resource name"), "{bad:?}: {err}");
            assert_eq!(
                err.code(),
                crate::api::error::ErrorCode::ConfigValidationError,
                "{bad:?}: {err}"
            );
        }

        let env = EnvGuard::acquire(&["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_MODEL"]);
        env.remove("AZURE_OPENAI_API_KEY");
        env.remove("AZURE_OPENAI_MODEL");
        for good in ["ab", "my-resource", &"r".repeat(64)] {
            let Err(err) = azure(good) else {
                panic!("valid name rejected: {good:?}")
            };
            assert!(
                !err.to_string().contains("resource name"),
                "{good:?} is valid; the failure must be env-related: {err}"
            );
        }
    }

    #[cfg(all(feature = "azure", feature = "testing"))]
    #[test]
    fn azure_builds_the_v1_client_from_env() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_MODEL"]);
        env.set("AZURE_OPENAI_API_KEY", "key");
        env.set("AZURE_OPENAI_MODEL", "my-deployment");
        let client = azure("my-resource").unwrap();
        assert_eq!(
            client.base_url(),
            "https://my-resource.openai.azure.com/openai/v1"
        );
        assert_eq!(client.model(), "my-deployment");
    }

    #[cfg(all(feature = "azure", feature = "testing"))]
    #[test]
    fn azure_requires_key_and_model() {
        let env = EnvGuard::acquire(&["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_MODEL"]);
        env.set("AZURE_OPENAI_API_KEY", "key");
        env.remove("AZURE_OPENAI_MODEL");
        let Err(err) = azure("res") else {
            panic!("missing AZURE_OPENAI_MODEL must fail the build");
        };
        assert!(err.to_string().contains("AZURE_OPENAI_MODEL"), "{err}");
        assert_eq!(
            err.code(),
            crate::api::error::ErrorCode::ConfigMissing,
            "{err}"
        );

        env.remove("AZURE_OPENAI_API_KEY");
        let Err(err) = azure("res") else {
            panic!("missing AZURE_OPENAI_API_KEY must fail the build");
        };
        assert!(err.to_string().contains("AZURE_OPENAI_API_KEY"), "{err}");
    }

    #[cfg(all(feature = "moonshot", feature = "testing"))]
    #[test]
    fn moonshot_builds_client_and_defaults_model() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["MOONSHOT_API_KEY", "MOONSHOT_MODEL"]);
        env.set("MOONSHOT_API_KEY", "key");
        env.remove("MOONSHOT_MODEL");
        let client = moonshot().unwrap();
        assert_eq!(client.base_url(), "https://api.moonshot.ai/v1");
        assert_eq!(client.model(), MOONSHOT_DEFAULT_MODEL);

        env.set("MOONSHOT_MODEL", "custom");
        assert_eq!(moonshot().unwrap().model(), "custom");
    }

    #[cfg(all(feature = "moonshot", feature = "testing"))]
    #[test]
    fn moonshot_requires_key() {
        let env = EnvGuard::acquire(&["MOONSHOT_API_KEY"]);
        env.remove("MOONSHOT_API_KEY");
        assert!(moonshot().is_err());
    }

    #[cfg(all(feature = "moonshot", feature = "testing"))]
    #[test]
    fn moonshot_builder_seeds_the_documented_facts() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["MOONSHOT_API_KEY", "MOONSHOT_MODEL"]);
        env.set("MOONSHOT_API_KEY", "key");
        env.remove("MOONSHOT_MODEL");
        let client = moonshot_builder().build().unwrap();
        assert_eq!(client.base_url(), MOONSHOT_BASE_URL);
        assert_eq!(client.model(), MOONSHOT_DEFAULT_MODEL);
    }

    #[cfg(all(feature = "moonshot", feature = "testing"))]
    #[test]
    fn explicit_overrides_beat_the_seeded_environment() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["MOONSHOT_API_KEY", "MOONSHOT_MODEL"]);
        env.set("MOONSHOT_API_KEY", "env-key");
        env.set("MOONSHOT_MODEL", "env-model");
        let client = moonshot_builder()
            .with_api_key("config-key")
            .with_model("config-model")
            .with_timeout(Duration::from_secs(31))
            .build()
            .unwrap();
        assert_eq!(client.model(), "config-model");
    }

    #[cfg(all(feature = "moonshot", feature = "testing"))]
    #[test]
    fn explicit_key_builds_without_env_key() {
        let env = EnvGuard::acquire(&["MOONSHOT_API_KEY"]);
        env.remove("MOONSHOT_API_KEY");
        let client = moonshot_builder().with_api_key("config-key").build();
        assert!(
            client.is_ok(),
            "explicit key must override the missing seed"
        );
    }

    #[cfg(all(feature = "moonshot", feature = "testing"))]
    #[test]
    fn moonshot_constructor_and_builder_agree() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["MOONSHOT_API_KEY", "MOONSHOT_MODEL"]);
        env.set("MOONSHOT_API_KEY", "key");
        env.set("MOONSHOT_MODEL", "same-model");
        let from_constructor = moonshot().unwrap();
        let from_builder = moonshot_builder().build().unwrap();
        assert_eq!(from_constructor.model(), from_builder.model());
        assert_eq!(from_constructor.base_url(), from_builder.base_url());
    }

    #[cfg(all(feature = "deepseek", feature = "testing"))]
    #[test]
    fn deepseek_builder_seeds_the_documented_facts() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["DEEPSEEK_API_KEY", "DEEPSEEK_MODEL"]);
        env.set("DEEPSEEK_API_KEY", "key");
        env.remove("DEEPSEEK_MODEL");
        let client = deepseek_builder().build().unwrap();
        assert_eq!(client.base_url(), DEEPSEEK_BASE_URL);
        assert_eq!(client.model(), DEEPSEEK_DEFAULT_MODEL);
    }

    #[cfg(all(feature = "grok", feature = "testing"))]
    #[test]
    fn grok_builder_missing_key_names_the_primary_variable() {
        let env = EnvGuard::acquire(&["XAI_API_KEY", "GROK_API_KEY"]);
        env.remove("XAI_API_KEY");
        env.remove("GROK_API_KEY");
        let err = grok_builder()
            .build()
            .err()
            .expect("build must fail without a key");
        assert!(
            err.to_string().contains("XAI_API_KEY"),
            "missing-key error must name the primary variable: {err}"
        );
    }

    #[cfg(all(feature = "grok", feature = "testing"))]
    #[test]
    fn grok_builder_seeds_the_documented_facts() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["XAI_API_KEY", "GROK_MODEL", "XAI_MODEL"]);
        env.set("XAI_API_KEY", "key");
        env.remove("GROK_MODEL");
        env.remove("XAI_MODEL");
        let client = grok_builder().build().unwrap();
        assert_eq!(client.base_url(), GROK_BASE_URL);
        assert_eq!(client.model(), GROK_DEFAULT_MODEL);
    }

    #[cfg(all(feature = "grok", feature = "testing"))]
    #[test]
    fn grok_builder_builds_from_the_alias_variable() {
        let env = EnvGuard::acquire(&["XAI_API_KEY", "GROK_API_KEY"]);
        env.remove("XAI_API_KEY");
        env.set("GROK_API_KEY", "alias-key");
        let client = grok_builder().build();
        assert!(
            client.is_ok(),
            "the alias variable must satisfy the seeded key"
        );
    }

    #[cfg(all(feature = "moonshot", feature = "testing"))]
    #[test]
    fn explicit_base_url_beats_the_seeded_endpoint() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["MOONSHOT_API_KEY"]);
        env.set("MOONSHOT_API_KEY", "key");
        let client = moonshot_builder()
            .with_base_url("https://moonshot.example/v1/")
            .build()
            .unwrap();
        assert_eq!(
            client.base_url(),
            "https://moonshot.example/v1",
            "an explicit base URL must override the seeded endpoint (trailing slash trimmed)"
        );
    }

    #[cfg(all(feature = "moonshot", feature = "testing"))]
    #[test]
    fn empty_seeded_values_are_accepted_as_before() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["MOONSHOT_API_KEY", "MOONSHOT_MODEL"]);
        env.set("MOONSHOT_API_KEY", "");
        env.set("MOONSHOT_MODEL", "");
        let client = moonshot_builder().build();
        assert!(
            client.is_ok(),
            "an empty environment value is set, not missing — used verbatim, \
             matching the constructors' historical behavior"
        );
        assert_eq!(client.unwrap().model(), "");
    }

    #[cfg(all(feature = "deepseek", feature = "testing"))]
    #[test]
    fn deepseek_builder_overrides_beat_the_seeded_environment() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["DEEPSEEK_API_KEY", "DEEPSEEK_MODEL"]);
        env.set("DEEPSEEK_API_KEY", "env-key");
        env.set("DEEPSEEK_MODEL", "env-model");
        let client = deepseek_builder()
            .with_api_key("config-key")
            .with_model("config-model")
            .build()
            .unwrap();
        assert_eq!(client.model(), "config-model");
    }

    #[cfg(all(feature = "grok", feature = "testing"))]
    #[test]
    fn grok_builder_model_override_beats_the_seeded_environment() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["XAI_API_KEY", "GROK_MODEL"]);
        env.set("XAI_API_KEY", "key");
        env.set("GROK_MODEL", "env-model");
        let client = grok_builder().with_model("config-model").build().unwrap();
        assert_eq!(client.model(), "config-model");
    }

    #[cfg(all(feature = "azure", feature = "testing"))]
    #[test]
    fn azure_builder_overrides_beat_the_seeded_environment() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_MODEL"]);
        env.set("AZURE_OPENAI_API_KEY", "env-key");
        env.set("AZURE_OPENAI_MODEL", "env-deployment");
        let client = azure_builder("my-resource")
            .with_api_key("config-key")
            .with_model("config-deployment")
            .build()
            .unwrap();
        assert_eq!(client.model(), "config-deployment");
    }

    #[cfg(all(feature = "ollama", feature = "testing"))]
    #[test]
    fn ollama_builder_explicit_key_and_endpoint_beat_the_environment() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["OLLAMA_BASE_URL", "OLLAMA_API_KEY"]);
        env.remove("OLLAMA_BASE_URL");
        env.remove("OLLAMA_API_KEY");
        let client = ollama_builder("llama3")
            .with_api_key("config-key")
            .with_base_url("http://10.0.0.8:11434/v1")
            .build()
            .unwrap();
        assert_eq!(
            client.base_url(),
            "http://10.0.0.8:11434/v1",
            "an explicit endpoint must override the localhost seed"
        );
    }

    #[cfg(all(feature = "azure", feature = "testing"))]
    #[test]
    fn azure_builder_rejects_invalid_resource_with_the_constructor_message() {
        let err = azure_builder("under_score")
            .build()
            .err()
            .expect("an invalid resource name must be rejected");
        assert!(
            err.to_string().contains(
                "azure: resource name \"under_score\" must be 2–64 characters of \
                 alphanumerics and hyphens, starting and ending with an alphanumeric"
            ),
            "the constructor's validation message must be preserved: {err}"
        );
    }

    #[cfg(all(feature = "azure", feature = "testing"))]
    #[test]
    fn azure_builder_reports_the_resource_before_the_credential() {
        let env = EnvGuard::acquire(&["AZURE_OPENAI_API_KEY"]);
        env.remove("AZURE_OPENAI_API_KEY");
        let err = azure_builder("under_score")
            .build()
            .err()
            .expect("an invalid resource name must be rejected");
        assert!(
            err.to_string().contains("resource name"),
            "the resource check precedes the credential check: {err}"
        );
    }

    #[cfg(all(feature = "azure", feature = "testing"))]
    #[test]
    fn azure_builder_requires_a_model_naming_the_env_var() {
        let env = EnvGuard::acquire(&["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_MODEL"]);
        env.set("AZURE_OPENAI_API_KEY", "key");
        env.remove("AZURE_OPENAI_MODEL");
        let err = azure_builder("my-resource")
            .build()
            .err()
            .expect("build must fail without a model");
        assert!(
            err.to_string().contains("AZURE_OPENAI_MODEL"),
            "missing-model error must name the variable: {err}"
        );
        let client = azure_builder("my-resource")
            .with_model("config-deployment")
            .build();
        assert!(
            client.is_ok(),
            "an explicit model must override the missing seed"
        );
    }

    #[cfg(all(feature = "ollama", feature = "testing"))]
    #[test]
    fn ollama_builder_seeds_local_defaults_and_cloud_env() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["OLLAMA_BASE_URL", "OLLAMA_API_KEY"]);
        env.remove("OLLAMA_BASE_URL");
        env.remove("OLLAMA_API_KEY");
        let local = ollama_builder("llama3").build().unwrap();
        assert_eq!(local.base_url(), "http://localhost:11434/v1");

        env.set("OLLAMA_BASE_URL", "https://api.ollama.com/v1");
        env.set("OLLAMA_API_KEY", "cloud-key");
        let cloud = ollama_builder("llama3").build().unwrap();
        assert_eq!(cloud.base_url(), "https://api.ollama.com/v1");
    }

    #[cfg(all(feature = "self_hosted", feature = "testing"))]
    #[test]
    fn self_hosted_builder_seeds_defaults_and_env_override() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["SELF_HOSTED_BASE_URL", "OPENAI_API_KEY"]);
        env.remove("SELF_HOSTED_BASE_URL");
        env.remove("OPENAI_API_KEY");
        let client = self_hosted_builder("qwen3-coder-30b").build().unwrap();
        assert_eq!(
            client.base_url(),
            "http://localhost:8080/v1",
            "llama.cpp's default port is the seed; vLLM and LM Studio override via \
             SELF_HOSTED_BASE_URL or the builder"
        );
        assert_eq!(client.model(), "qwen3-coder-30b");

        env.set("SELF_HOSTED_BASE_URL", "http://10.0.0.9:8000/v1");
        let client = self_hosted_builder("qwen3-coder-30b").build().unwrap();
        assert_eq!(
            client.base_url(),
            "http://10.0.0.9:8000/v1",
            "SELF_HOSTED_BASE_URL overrides the seed"
        );
    }

    #[cfg(all(feature = "self_hosted", feature = "testing"))]
    #[test]
    fn self_hosted_builder_overrides_beat_the_seeded_environment() {
        // Precedence has three layers on this seam — seed, environment,
        // explicit builder call — and the top one is the caller's
        // word: with `SELF_HOSTED_BASE_URL` pointing somewhere else, an
        // explicit `with_base_url` on the builder still wins. A
        // reversed layering would silently relocate a deliberately
        // placed endpoint to whatever the ambient shell happened to
        // carry.
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["SELF_HOSTED_BASE_URL", "OPENAI_API_KEY"]);
        env.remove("OPENAI_API_KEY");
        env.set("SELF_HOSTED_BASE_URL", "http://10.0.0.9:8000/v1");
        let client = self_hosted_builder("qwen3-coder-30b")
            .with_base_url("http://explicit:9000/v1")
            .with_timeout(std::time::Duration::from_secs(120))
            .build()
            .unwrap();
        assert_eq!(
            client.base_url(),
            "http://explicit:9000/v1",
            "the explicit builder call outranks the ambient environment"
        );
        assert_eq!(
            client.model(),
            "qwen3-coder-30b",
            "layering knobs leaves the seeding untouched"
        );
    }

    #[cfg(all(feature = "openai", feature = "testing"))]
    #[test]
    fn self_hosted_key_prefers_the_environment_and_falls_back_to_the_placeholder() {
        // The shipped constructor's key rule: the placeholder fills
        // the header when nothing is configured, a real key in the
        // environment wins. The preset deliberately does not consult
        // this rule — its placeholder-only contract is pinned on the
        // wire by the capture tests below.
        let env = EnvGuard::acquire(&["OPENAI_API_KEY"]);
        env.remove("OPENAI_API_KEY");
        assert_eq!(
            self_hosted_key(),
            "self-hosted",
            "the placeholder seeds a key that need only be present"
        );
        env.set("OPENAI_API_KEY", "gpu-room-key");
        assert_eq!(
            self_hosted_key(),
            "gpu-room-key",
            "a real key in the environment wins over the placeholder"
        );
    }

    /// Bind a one-shot server that returns the verbatim request text
    /// after answering 500, so a client's headers land in the test.
    #[cfg(all(feature = "self_hosted", feature = "testing"))]
    async fn capture_request_server() -> (String, tokio::task::JoinHandle<String>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let n = sock.read(&mut buf).await.unwrap();
            let head = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n";
            drop(sock.write_all(head.as_bytes()).await);
            String::from_utf8_lossy(&buf[..n]).into_owned()
        });
        (format!("http://{addr}"), server)
    }

    #[cfg(all(feature = "self_hosted", feature = "testing"))]
    #[tokio::test]
    async fn the_preset_sends_the_placeholder_key_on_the_wire() {
        // The call-site half of the one-seeding-site property: not the
        // helper's value but the bytes on the wire. With no key
        // configured, the preset's request must carry the placeholder
        // in `Authorization` — proof the builder seeds what the rule
        // says it seeds.
        use crate::api::ApiClient as _;
        let env = EnvGuard::acquire(&["OPENAI_API_KEY", "SELF_HOSTED_BASE_URL"]);
        env.remove("OPENAI_API_KEY");
        env.remove("SELF_HOSTED_BASE_URL");

        let (url, server) = capture_request_server().await;
        let client = self_hosted_builder("m")
            .with_base_url(&url)
            .build()
            .unwrap();
        {
            use futures::StreamExt as _;
            let mut stream = client.stream_messages_with_options(
                &crate::api::StreamRequest::new(vec![]),
                crate::structured::RequestOptions::default(),
            );
            let _ = stream.next().await;
        }
        let request = server.await.unwrap();
        let auth = request
            .lines()
            .find(|line| line.to_ascii_lowercase().starts_with("authorization:"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        assert_eq!(
            auth,
            format!("authorization: bearer {SELF_HOSTED_PLACEHOLDER_KEY}"),
            "the unconfigured preset must carry the placeholder: {request}"
        );
    }

    #[cfg(all(feature = "self_hosted", feature = "testing"))]
    #[tokio::test]
    async fn the_preset_never_carries_the_ambient_openai_key_to_a_self_hosted_endpoint() {
        // The security contract of the placeholder-only decision,
        // pinned at the header: a user with `OPENAI_API_KEY` exported
        // — the common case — who points the preset at any
        // self-hosted endpoint must transmit the placeholder, never
        // the ambient credential. Red under the fold's first shape,
        // which seeded the env key onto user-chosen hosts.
        use crate::api::ApiClient as _;
        let env = EnvGuard::acquire(&["OPENAI_API_KEY", "SELF_HOSTED_BASE_URL"]);
        env.set("OPENAI_API_KEY", "sk-real-openai-credential");
        env.remove("SELF_HOSTED_BASE_URL");

        let (url, server) = capture_request_server().await;
        let client = self_hosted_builder("m")
            .with_base_url(&url)
            .build()
            .unwrap();
        {
            use futures::StreamExt as _;
            let mut stream = client.stream_messages_with_options(
                &crate::api::StreamRequest::new(vec![]),
                crate::structured::RequestOptions::default(),
            );
            let _ = stream.next().await;
        }
        let request = server.await.unwrap();
        let auth = request
            .lines()
            .find(|line| line.to_ascii_lowercase().starts_with("authorization:"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        assert_eq!(
            auth,
            format!("authorization: bearer {SELF_HOSTED_PLACEHOLDER_KEY}"),
            "the configured-elsewhere preset must still carry only the placeholder: {request}"
        );
        assert!(
            !request.contains("sk-real-openai-credential"),
            "the ambient OpenAI credential must never ride to a self-hosted endpoint: {request}"
        );
    }

    #[cfg(all(feature = "zai", feature = "testing"))]
    #[test]
    fn zai_builder_seeds_the_anthropic_compatible_facts() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["ZAI_API_KEY", "ZAI_MODEL"]);
        env.set("ZAI_API_KEY", "key");
        env.remove("ZAI_MODEL");
        let client = zai_builder().build().unwrap();
        assert_eq!(client.base_url(), ZAI_BASE_URL);
        assert_eq!(client.model(), ZAI_DEFAULT_MODEL);
    }

    #[cfg(all(feature = "zai", feature = "testing"))]
    #[test]
    fn zai_builder_builds_from_the_alias_variable() {
        let env = EnvGuard::acquire(&["ZAI_API_KEY", "ZHIPUAI_API_KEY"]);
        env.remove("ZAI_API_KEY");
        env.set("ZHIPUAI_API_KEY", "alias-key");
        let client = zai_builder().build();
        assert!(
            client.is_ok(),
            "the alias variable must satisfy the seeded key"
        );
    }

    #[cfg(all(feature = "zai", feature = "testing"))]
    #[test]
    fn zai_builder_missing_key_names_the_primary_variable() {
        let env = EnvGuard::acquire(&["ZAI_API_KEY", "ZHIPUAI_API_KEY"]);
        env.remove("ZAI_API_KEY");
        env.remove("ZHIPUAI_API_KEY");
        let err = zai_builder()
            .build()
            .err()
            .expect("build must fail without a key");
        assert!(
            err.to_string().contains("ZAI_API_KEY"),
            "missing-key error must name the primary variable: {err}"
        );
    }

    #[cfg(all(feature = "zai", feature = "testing"))]
    #[test]
    fn zai_constructor_and_builder_agree() {
        use crate::api::ApiClient as _;

        let env = EnvGuard::acquire(&["ZAI_API_KEY", "ZAI_MODEL"]);
        env.set("ZAI_API_KEY", "key");
        env.set("ZAI_MODEL", "same-model");
        let from_constructor = zai().unwrap();
        let from_builder = zai_builder().build().unwrap();
        assert_eq!(from_constructor.model(), from_builder.model());
        assert_eq!(from_constructor.base_url(), from_builder.base_url());
    }

    #[cfg(any(
        feature = "ollama",
        feature = "deepseek",
        feature = "grok",
        feature = "zai",
        feature = "openai"
    ))]
    #[cfg(all(
        any(feature = "deepseek", feature = "grok", feature = "zai"),
        feature = "testing"
    ))]
    #[test]
    fn env_or_fallback_primary_set() {
        let env = EnvGuard::acquire(&["LOOPCTL_TEST_PRIMARY", "LOOPCTL_TEST_FALLBACK"]);
        env.set("LOOPCTL_TEST_PRIMARY", "primary-val");
        env.remove("LOOPCTL_TEST_FALLBACK");
        assert_eq!(
            env_or_fallback("LOOPCTL_TEST_PRIMARY", "LOOPCTL_TEST_FALLBACK"),
            Some("primary-val".into())
        );
    }

    #[cfg(all(
        any(feature = "deepseek", feature = "grok", feature = "zai"),
        feature = "testing"
    ))]
    #[test]
    fn env_or_fallback_fallback_used_when_primary_missing() {
        let env = EnvGuard::acquire(&["LOOPCTL_TEST_PRIMARY2", "LOOPCTL_TEST_FALLBACK2"]);
        env.remove("LOOPCTL_TEST_PRIMARY2");
        env.set("LOOPCTL_TEST_FALLBACK2", "fallback-val");
        assert_eq!(
            env_or_fallback("LOOPCTL_TEST_PRIMARY2", "LOOPCTL_TEST_FALLBACK2"),
            Some("fallback-val".into())
        );
    }

    #[cfg(all(
        any(feature = "deepseek", feature = "grok", feature = "zai"),
        feature = "testing"
    ))]
    #[test]
    fn env_or_fallback_none_when_both_missing() {
        let env = EnvGuard::acquire(&["LOOPCTL_TEST_NEITHER_A", "LOOPCTL_TEST_NEITHER_B"]);
        env.remove("LOOPCTL_TEST_NEITHER_A");
        env.remove("LOOPCTL_TEST_NEITHER_B");
        assert_eq!(
            env_or_fallback("LOOPCTL_TEST_NEITHER_A", "LOOPCTL_TEST_NEITHER_B"),
            None
        );
    }

    #[cfg(all(
        any(
            feature = "ollama",
            feature = "deepseek",
            feature = "grok",
            feature = "zai",
            feature = "openai"
        ),
        feature = "testing"
    ))]
    #[test]
    fn env_or_default_uses_env_when_set() {
        let env = EnvGuard::acquire(&["LOOPCTL_TEST_DEFAULT"]);
        env.set("LOOPCTL_TEST_DEFAULT", "from-env");
        assert_eq!(
            env_or_default("LOOPCTL_TEST_DEFAULT", "fallback"),
            "from-env"
        );
    }

    #[cfg(all(
        any(
            feature = "ollama",
            feature = "deepseek",
            feature = "grok",
            feature = "zai",
            feature = "openai"
        ),
        feature = "testing"
    ))]
    #[test]
    fn env_or_default_uses_default_when_unset() {
        let env = EnvGuard::acquire(&["LOOPCTL_TEST_DEFAULT2"]);
        env.remove("LOOPCTL_TEST_DEFAULT2");
        assert_eq!(
            env_or_default("LOOPCTL_TEST_DEFAULT2", "fallback"),
            "fallback"
        );
    }

    #[cfg(all(
        any(
            feature = "deepseek",
            feature = "grok",
            feature = "zai",
            feature = "azure",
            feature = "moonshot"
        ),
        feature = "testing"
    ))]
    #[test]
    fn env_key_primary_set() {
        let env = EnvGuard::acquire(&["LOOPCTL_TEST_KEY_PRIMARY", "LOOPCTL_TEST_KEY_FALLBACK"]);
        env.set("LOOPCTL_TEST_KEY_PRIMARY", "secret");
        env.remove("LOOPCTL_TEST_KEY_FALLBACK");
        assert_eq!(
            env_key(
                "LOOPCTL_TEST_KEY_PRIMARY",
                Some("LOOPCTL_TEST_KEY_FALLBACK")
            ),
            Some("secret".to_string())
        );
    }

    #[cfg(all(
        any(
            feature = "deepseek",
            feature = "grok",
            feature = "zai",
            feature = "azure",
            feature = "moonshot"
        ),
        feature = "testing"
    ))]
    #[test]
    fn env_key_fallback_used() {
        let env = EnvGuard::acquire(&["LOOPCTL_TEST_KEY_PRIMARY2", "LOOPCTL_TEST_KEY_FALLBACK2"]);
        env.remove("LOOPCTL_TEST_KEY_PRIMARY2");
        env.set("LOOPCTL_TEST_KEY_FALLBACK2", "fallback-secret");
        assert_eq!(
            env_key(
                "LOOPCTL_TEST_KEY_PRIMARY2",
                Some("LOOPCTL_TEST_KEY_FALLBACK2")
            ),
            Some("fallback-secret".to_string())
        );
    }

    #[cfg(all(
        any(
            feature = "deepseek",
            feature = "grok",
            feature = "zai",
            feature = "azure",
            feature = "moonshot"
        ),
        feature = "testing"
    ))]
    #[test]
    fn env_key_without_alias_reads_primary() {
        let env = EnvGuard::acquire(&["LOOPCTL_TEST_KEY_ONLY"]);
        env.set("LOOPCTL_TEST_KEY_ONLY", "only-val");
        assert_eq!(
            env_key("LOOPCTL_TEST_KEY_ONLY", None),
            Some("only-val".to_string())
        );
    }

    #[cfg(all(
        any(
            feature = "deepseek",
            feature = "grok",
            feature = "zai",
            feature = "azure",
            feature = "moonshot"
        ),
        feature = "testing"
    ))]
    #[test]
    fn env_key_is_none_when_missing() {
        let env = EnvGuard::acquire(&["LOOPCTL_TEST_MISSING_KEY"]);
        env.remove("LOOPCTL_TEST_MISSING_KEY");
        assert_eq!(env_key("LOOPCTL_TEST_MISSING_KEY", None), None);
    }

    #[cfg(all(
        any(
            feature = "deepseek",
            feature = "grok",
            feature = "zai",
            feature = "azure",
            feature = "moonshot"
        ),
        feature = "testing"
    ))]
    #[test]
    fn env_key_is_none_when_both_missing() {
        let env = EnvGuard::acquire(&["LOOPCTL_TEST_MISSING_A", "LOOPCTL_TEST_MISSING_B"]);
        env.remove("LOOPCTL_TEST_MISSING_A");
        env.remove("LOOPCTL_TEST_MISSING_B");
        assert_eq!(
            env_key("LOOPCTL_TEST_MISSING_A", Some("LOOPCTL_TEST_MISSING_B")),
            None
        );
    }

    #[cfg(all(feature = "ollama", feature = "testing"))]
    #[test]
    fn ollama_client_builds_with_defaults() {
        use crate::api::ApiClient;
        let env = EnvGuard::acquire(&["OLLAMA_BASE_URL"]);
        env.remove("OLLAMA_BASE_URL");
        let client = ollama("llama3").unwrap();
        assert_eq!(client.model(), "llama3");
    }

    #[cfg(all(feature = "ollama", feature = "testing"))]
    #[test]
    fn ollama_client_respects_base_url_env() {
        use crate::api::ApiClient;
        let env = EnvGuard::acquire(&["OLLAMA_BASE_URL"]);
        env.set("OLLAMA_BASE_URL", "http://my-host:1234/v1");
        let client = ollama("test-model").unwrap();
        assert_eq!(client.model(), "test-model");
    }

    #[cfg(all(feature = "ollama", feature = "testing"))]
    #[test]
    fn ollama_client_uses_api_key_when_set() {
        use crate::api::ApiClient;
        let env = EnvGuard::acquire(&["OLLAMA_BASE_URL", "OLLAMA_API_KEY"]);
        env.remove("OLLAMA_BASE_URL");
        env.set("OLLAMA_API_KEY", "my-cloud-key");
        // Should build successfully with the cloud key — no network call.
        let client = ollama("llama3").unwrap();
        assert_eq!(client.model(), "llama3");
    }

    #[cfg(all(feature = "ollama", feature = "testing"))]
    #[test]
    fn ollama_client_defaults_to_local_without_key() {
        use crate::api::ApiClient;
        let env = EnvGuard::acquire(&["OLLAMA_BASE_URL", "OLLAMA_API_KEY"]);
        env.remove("OLLAMA_BASE_URL");
        env.remove("OLLAMA_API_KEY");
        // Should still build — local Ollama doesn't need a real key.
        let client = ollama("llama3").unwrap();
        assert_eq!(client.model(), "llama3");
    }

    #[cfg(feature = "openai")]
    #[test]
    fn self_hosted_client_builds() {
        use crate::api::ApiClient;
        let client = self_hosted("http://localhost:8080/v1", "my-model").unwrap();
        assert_eq!(client.model(), "my-model");
    }

    /// Build a `Role::System` message carrying the given text parts.
    ///
    /// Test helper for the request-shaping pins on the Anthropic and
    /// Gemini paths, where the system lane arrives as text parts rather
    /// than a plain string; the feature gate mirrors the two providers
    /// whose builders it feeds. Production code builds system lanes
    /// through the request builders directly.
    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    fn sys_msg(texts: &[&str]) -> crate::message::Message {
        use crate::message::{MessagePart, Role};
        let parts: Vec<MessagePart> = texts.iter().map(|t| MessagePart::text(*t)).collect();
        crate::message::Message::new(Role::System, parts)
    }

    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    #[test]
    fn fold_system_no_system_messages_no_caller_returns_none() {
        let msgs = [crate::message::Message::user("hi")];
        let (non_system, system) = fold_system_messages(&msgs, None);
        assert_eq!(non_system.len(), 1);
        assert!(system.is_none(), "no system content → None");
    }

    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    #[test]
    fn fold_system_caller_only_passes_through() {
        let msgs = [crate::message::Message::user("hi")];
        let (non_system, system) = fold_system_messages(&msgs, Some("be brief"));
        assert_eq!(non_system.len(), 1);
        assert_eq!(system.as_deref(), Some("be brief"));
    }

    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    #[test]
    fn fold_system_single_system_message_removed_and_folded() {
        let msgs = [
            crate::message::Message::user("hello"),
            sys_msg(&["stay on task"]),
            crate::message::Message::assistant("working"),
        ];
        let (non_system, system) = fold_system_messages(&msgs, None);
        assert_eq!(non_system.len(), 2, "system message filtered out");
        assert_eq!(system.as_deref(), Some("stay on task"));
    }

    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    #[test]
    fn fold_system_caller_prompt_prepended_to_folded() {
        let msgs = [crate::message::Message::user("hi"), sys_msg(&["reminder"])];
        let (_non_system, system) = fold_system_messages(&msgs, Some("be brief"));
        let system = system.expect("merged system is Some");
        assert!(
            system.starts_with("be brief"),
            "caller prompt first: got {system:?}"
        );
        assert!(
            system.contains("reminder"),
            "folded text appended: got {system:?}"
        );
        assert!(
            system.contains('\n'),
            "caller and folded are newline-separated: got {system:?}"
        );
    }

    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    #[test]
    fn fold_system_multiple_system_messages_joined_with_newlines() {
        let msgs = [
            sys_msg(&["first reminder"]),
            crate::message::Message::user("hi"),
            sys_msg(&["second reminder"]),
        ];
        let (non_system, system) = fold_system_messages(&msgs, None);
        assert_eq!(non_system.len(), 1, "both system messages filtered");
        let system = system.expect("folded text is Some");
        assert_eq!(system, "first reminder\nsecond reminder");
    }

    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    #[test]
    fn fold_system_only_text_parts_are_folded() {
        // A System message carrying a tool-call part (unusual, but defensive):
        // only the text parts contribute to the fold.
        use crate::message::{MessagePart, Role};
        let system_msg = crate::message::Message::new(
            Role::System,
            vec![
                MessagePart::text("keep this"),
                MessagePart::tool_call("id", "some_tool", serde_json::json!({})),
            ],
        );
        let msgs = [crate::message::Message::user("hi"), system_msg];
        let (_non_system, system) = fold_system_messages(&msgs, None);
        assert_eq!(system.as_deref(), Some("keep this"));
    }

    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    #[test]
    fn fold_system_preserves_relative_order_of_non_system_messages() {
        let msgs = [
            crate::message::Message::user("first"),
            sys_msg(&["mid reminder"]),
            crate::message::Message::assistant("second"),
            crate::message::Message::user("third"),
        ];
        let (non_system, _system) = fold_system_messages(&msgs, None);
        let texts: Vec<&str> = non_system
            .iter()
            .flat_map(|m| {
                m.parts.iter().filter_map(|p| match p {
                    crate::message::MessagePart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
            })
            .collect();
        assert_eq!(texts, vec!["first", "second", "third"]);
    }

    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    #[test]
    fn fold_system_empty_text_part_contributes_nothing() {
        // A System message whose text is empty: folded string stays empty, so
        // with no caller prompt the result is None.
        let msgs = [sys_msg(&[""])];
        let (non_system, system) = fold_system_messages(&msgs, None);
        assert!(non_system.is_empty(), "system message still filtered");
        assert!(
            system.is_none(),
            "empty folded text and no caller → None (got {system:?})"
        );
    }

    #[cfg(any(feature = "anthropic", feature = "gemini"))]
    #[test]
    fn fold_system_multiple_text_parts_in_one_message_joined() {
        let msgs = [sys_msg(&["part one", "part two"])];
        let (_non_system, system) = fold_system_messages(&msgs, None);
        assert_eq!(system.as_deref(), Some("part one\npart two"));
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn default_builds_clean() {
        assert!(HttpClientConfig::default().build().is_ok());
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn accepts_injected_http_client() {
        let shared = reqwest::Client::new();
        let config = HttpClientConfig::default().with_http_client(shared);
        assert!(config.build().is_ok());
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn injected_client_supersedes_timeouts() {
        let shared = reqwest::Client::builder()
            .timeout(Duration::from_secs(1))
            .build()
            .unwrap();
        let config = HttpClientConfig::default()
            .with_http_client(shared)
            .with_timeout(Duration::from_secs(99));
        assert!(config.build().is_ok());
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn pool_knobs_build_clean() {
        let config = HttpClientConfig::default()
            .with_pool_max_idle_per_host(4)
            .with_pool_idle_timeout(Duration::from_secs(30))
            .with_tcp_keepalive(Duration::from_secs(90));
        assert!(config.build().is_ok());
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn tcp_nodelay_default_is_true() {
        assert!(HttpClientConfig::default().tcp_nodelay);
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn with_tcp_nodelay_can_disable() {
        let config = HttpClientConfig::default().with_tcp_nodelay(false);
        assert!(!config.tcp_nodelay);
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn injected_client_ignores_pool_knobs() {
        let shared = reqwest::Client::new();
        let config = HttpClientConfig::default()
            .with_http_client(shared)
            .with_pool_max_idle_per_host(4)
            .with_pool_idle_timeout(Duration::from_secs(30));
        assert!(config.build().is_ok());
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    /// A transport that answers nothing; its name is what the pins read.
    #[derive(Debug)]
    struct NamedTransport(&'static str);

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    impl HttpTransport for NamedTransport {
        fn send(
            &self,
            _request: TransportRequest,
        ) -> crate::transport::BoxSendFuture<Result<TransportResponse, ApiError>> {
            Box::pin(async { Err(ApiError::http("a named transport never answers")) })
        }

        fn name(&self) -> &'static str {
            self.0
        }
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn build_transport_wraps_a_configured_client_in_the_reqwest_carrier() {
        let transport = HttpClientConfig::default()
            .with_pool_max_idle_per_host(4)
            .build_transport()
            .expect("a default configuration builds");
        assert_eq!(
            transport.name(),
            "reqwest",
            "no transport installed: the configured client is wrapped"
        );
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn build_transport_hands_back_an_installed_transport_over_an_injected_client() {
        let transport = HttpClientConfig::default()
            .with_http_client(reqwest::Client::new())
            .with_transport(Arc::new(NamedTransport("installed")))
            .build_transport()
            .expect("an installed transport needs no client");
        assert_eq!(
            transport.name(),
            "installed",
            "a builder that names both sends through the transport"
        );
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    async fn serve_once(
        status: u16,
        headers: String,
        body: Vec<u8>,
    ) -> (String, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            drop(sock.read(&mut buf).await);
            let extra = if headers.is_empty() {
                String::new()
            } else {
                format!("{headers}\r\n")
            };
            let head = format!(
                "HTTP/1.1 {status} OK\r\nContent-Length: {clen}\r\n{extra}\r\n",
                clen = body.len(),
            );
            drop(sock.write_all(head.as_bytes()).await);
            drop(sock.write_all(&body).await);
            drop(sock.flush().await);
        });
        (format!("http://{addr}"), handle)
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    async fn get_response(url: &str) -> TransportResponse {
        transport::ReqwestTransport::new(reqwest::Client::new())
            .send(TransportRequest::get(url, Vec::new()))
            .await
            .expect("request to test server must succeed")
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[tokio::test]
    async fn read_bounded_body_accepts_under_limit() {
        let body = b"{\"ok\":true}".to_vec();
        let (url, handle) = serve_once(200, String::new(), body.clone()).await;
        let resp = get_response(&url).await;
        let bytes = read_bounded_body(resp).await.expect("small body must pass");
        assert_eq!(bytes.as_ref(), body.as_slice());
        handle.await.unwrap();
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[tokio::test]
    async fn read_bounded_body_keeps_the_deadlines_prefix_and_wraps_the_rest() {
        // A chunk the request's own deadline cut carries the `request timed
        // out` prefix; wrapping it in reading context would hide it from
        // `is_timeout`, so the deadline's own error comes back as it
        // arrived while every other failure keeps the reading context.
        let cut = TransportResponse {
            status: 200,
            headers: Vec::new(),
            body: Box::pin(futures::stream::iter(vec![Err(ApiError::http(format!(
                "{}: carrier stalled",
                crate::api::error::TIMED_OUT_PREFIX
            )))])),
        };
        let error = read_bounded_body(cut)
            .await
            .expect_err("a deadline-cut body fails");
        assert!(
            error.is_timeout(),
            "the deadline's own error comes back as it arrived: {error}"
        );

        let plain = TransportResponse {
            status: 200,
            headers: Vec::new(),
            body: Box::pin(futures::stream::iter(vec![Err(ApiError::http(
                "connection reset",
            ))])),
        };
        let error = read_bounded_body(plain)
            .await
            .expect_err("a failed body read fails");
        assert!(
            !error.is_timeout() && error.to_string().contains("error reading response body"),
            "every other chunk failure keeps the reading context: {error}"
        );
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[tokio::test]
    async fn read_error_body_caps_chunked_oversized_response() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let written = std::sync::Arc::new(AtomicUsize::new(0));
        let counter = written.clone();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            drop(sock.read(&mut buf).await);
            let head = "HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\n\r\n";
            drop(sock.write_all(head.as_bytes()).await);
            let chunk = vec![b'x'; 16384];
            for _ in 0..16 {
                // Yield between chunks so the client task gets scheduled and
                // its early abort can interrupt the transfer (see the
                // Content-Length variant above for the buffering rationale).
                tokio::task::yield_now().await;
                if sock.write_all(&chunk).await.is_err() {
                    break;
                }
                counter.fetch_add(chunk.len(), Ordering::SeqCst);
                drop(sock.flush().await);
            }
        });

        let resp = get_response(&format!("http://{addr}")).await;
        let text = read_error_body(resp).await;
        server.await.unwrap();
        assert_eq!(
            text.len(),
            MAX_ERROR_BODY,
            "a chunked oversized error body must retain exactly the capped prefix"
        );
        assert!(
            text.iter().all(|&byte| byte == b'x'),
            "the retained prefix must be the body's leading bytes"
        );
        let total = written.load(Ordering::SeqCst);
        assert!(
            total < 16 * 16384,
            "the read must abort the transfer short of the full 256 KiB body; the server wrote {total} bytes"
        );
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[tokio::test]
    async fn read_bounded_body_rejects_oversized_content_length() {
        let body = vec![b'x'; MAX_RESPONSE_BODY + 1];
        let (url, handle) = serve_once(200, String::new(), body).await;
        let resp = get_response(&url).await;
        let err = read_bounded_body(resp)
            .await
            .expect_err("oversized body must reject");
        assert!(
            err.to_string().contains("too large"),
            "expected a too-large error, got: {err}"
        );
        handle.await.unwrap();
    }

    #[cfg(feature = "openai")]
    #[tokio::test]
    async fn error_body_read_is_bounded_by_the_cap() {
        use crate::api::ApiClient as _;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let written = std::sync::Arc::new(AtomicUsize::new(0));
        let counter = written.clone();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            drop(sock.read(&mut buf).await);
            let head = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 2097152\r\nConnection: close\r\n\r\n";
            drop(sock.write_all(head.as_bytes()).await);
            let chunk = vec![b'x'; 8192];
            for _ in 0..256 {
                // Yield between chunks: on kernels with multi-MiB socket
                // buffers the burst of non-blocking writes below never
                // returns Pending, so without this the server would finish
                // buffering the whole body before the client task ever runs
                // and its early abort could not interrupt the transfer.
                tokio::task::yield_now().await;
                if sock.write_all(&chunk).await.is_err() {
                    break;
                }
                counter.fetch_add(chunk.len(), Ordering::SeqCst);
                drop(sock.flush().await);
            }
        });

        let client = crate::provider::OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}"))
            .build()
            .expect("client builds");
        let result = client
            .create_message(&crate::api::StreamRequest::new(vec![]))
            .await;
        assert!(result.is_err(), "a 500 response must surface an error");
        server.await.unwrap();
        let total = written.load(Ordering::SeqCst);
        assert!(
            total < 2 * 1024 * 1024,
            "the error-body cap (8 KiB) must stop the read short of the declared 2 MiB body; the server wrote {total} bytes"
        );
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn sse_data_payload_accepts_spaced_and_compact_forms() {
        assert_eq!(sse_data_payload("data: {\"a\":1}"), Some("{\"a\":1}"));
        assert_eq!(sse_data_payload("data:{\"a\":1}"), Some("{\"a\":1}"));
        assert_eq!(
            sse_data_payload("data:  two spaces"),
            Some(" two spaces"),
            "only the first space after the colon is framing; a second space is payload"
        );
        assert_eq!(
            sse_data_payload("data:"),
            Some(""),
            "a bare data field carries an empty payload, not a skipped line"
        );
        assert_eq!(sse_data_payload("event: message_start"), None);
        assert_eq!(sse_data_payload(": keep-alive comment"), None);
        assert_eq!(
            sse_data_payload("DATA: {\"a\":1}"),
            None,
            "SSE field names are case-sensitive; only lowercase data fields carry payloads"
        );
    }

    #[cfg(feature = "anthropic")]
    #[test]
    fn sse_event_type_accepts_spaced_and_compact_forms() {
        assert_eq!(
            sse_event_type("event: message_start"),
            Some("message_start")
        );
        assert_eq!(sse_event_type("event:message_start"), Some("message_start"));
        assert_eq!(
            sse_event_type("event:  two spaces"),
            Some(" two spaces"),
            "only the first space after the colon is framing; a second space is part of the name"
        );
        assert_eq!(
            sse_event_type("event:"),
            Some(""),
            "a bare event field carries an empty name, not a skipped line"
        );
        assert_eq!(sse_event_type("data: {}"), None);
        assert_eq!(
            sse_event_type("EVENT: message_start"),
            None,
            "SSE field names are case-sensitive; only lowercase event fields name events"
        );
    }

    #[cfg(all(feature = "zai", feature = "testing"))]
    #[test]
    fn zai_default_model_matches_the_documented_default() {
        use crate::api::ApiClient;

        let env = EnvGuard::acquire(&["ZAI_API_KEY", "ZAI_MODEL"]);
        env.set("ZAI_API_KEY", "test-key");
        env.remove("ZAI_MODEL");
        let client = zai().expect("client builds with the test key");
        assert_eq!(
            client.model(),
            "glm-4.7",
            "the deliberate default is glm-4.7; the doc was corrected to match"
        );
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn the_status_table_types_a_failure_without_headers() {
        let delay = std::time::Duration::from_secs(12);

        let unauthorized = classify_error_response_inner(401, "bad key".to_string(), None);
        assert!(
            matches!(
                &unauthorized,
                ApiError::Auth(msg, None) if msg == "Invalid API key: HTTP 401: bad key"
            ),
            "401 is a permanent rejection carrying the invalid-key wording: {unauthorized:?}"
        );
        let forbidden = classify_error_response_inner(403, "forbidden".to_string(), None);
        assert!(
            matches!(
                &forbidden,
                ApiError::Auth(msg, None) if msg == "HTTP 403: forbidden"
            ),
            "403 is the other permanent rejection, without the key prefix: {forbidden:?}"
        );

        for status in [429_u16, 503, 529] {
            let limited =
                classify_error_response_inner(status, "slow down".to_string(), Some(delay));
            let ApiError::RateLimit {
                retry_after,
                message,
                ..
            } = &limited
            else {
                panic!("{status} must classify as RateLimit, got {limited:?}");
            };
            assert_eq!(
                *retry_after,
                Some(delay),
                "the rate-limit family carries the server-advised delay"
            );
            assert_eq!(
                message,
                &format!("HTTP {status}: slow down"),
                "the status stays readable in the message the retry ladder logs"
            );
        }

        for status in [400_u16, 404, 408, 500] {
            let other = classify_error_response_inner(status, "nope".to_string(), None);
            assert!(
                matches!(&other, ApiError::Http(msg, None) if msg == &format!("HTTP {status}: nope")),
                "{status} stays a status-tagged transport failure, never auth or rate limit: {other:?}"
            );
        }
        let mistyped = classify_error_response_inner(428, "away".to_string(), Some(delay));
        assert!(
            matches!(&mistyped, ApiError::Http(..)),
            "a delay on a status outside the rate-limit family does not retype it: {mistyped:?}"
        );
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    #[test]
    fn the_pure_classifier_carries_no_forensics() {
        for status in [401_u16, 403, 429, 500, 503, 529] {
            let error = classify_error_response_inner(status, "body".to_string(), None);
            assert!(
                error.provider_meta().is_empty(),
                "the header-free path captured nothing, so no error may claim an \
                 id or a quota state: {error:?}"
            );
        }

        let carried = classify_error_response(
            500,
            "boom".to_string(),
            None,
            crate::api::error::ProviderMeta::with_request_id("req-7"),
        );
        assert_eq!(
            carried.provider_meta().request_id.as_deref(),
            Some("req-7"),
            "the entry point attaches the meta captured from the same response"
        );
        assert!(
            carried.to_string().ends_with(" [req req-7]"),
            "the id the response carried surfaces in the diagnostic text: {carried}"
        );
    }

    #[cfg(feature = "openai")]
    fn client_at(base_url: &str) -> OpenAiClient {
        OpenAiClient::builder()
            .with_api_key("probe-key")
            .with_base_url(base_url)
            .with_model("probe-model")
            .build()
            .expect("a builder pointed at a local URL builds")
    }

    #[cfg(feature = "openai")]
    async fn refused_url() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        format!("http://{addr}")
    }

    #[cfg(feature = "openai")]
    #[tokio::test]
    async fn list_models_classifies_auth_vs_rate_limit_vs_network() {
        use crate::api::ApiClient;
        use crate::api::error::ErrorCode;
        use crate::api::probe::ProbeClass;

        let cases = [
            (401_u16, ErrorCode::AuthInvalidKey, ProbeClass::Auth),
            (403, ErrorCode::AuthFailed, ProbeClass::Auth),
            (429, ErrorCode::ApiRateLimited, ProbeClass::RateLimited),
            (500, ErrorCode::HttpResponseError, ProbeClass::Server),
            (404, ErrorCode::HttpRequestError, ProbeClass::Answered),
        ];
        for (status, expected_code, expected_class) in cases {
            let headers = if status == 429 {
                "Retry-After: 7".to_string()
            } else {
                String::new()
            };
            let (url, handle) = serve_once(status, headers, b"nope".to_vec()).await;
            let err = client_at(&url)
                .list_models()
                .await
                .expect_err("a failing listing must return the classified error");
            assert_eq!(
                err.code(),
                expected_code,
                "{status} must classify to {expected_code:?} on the listing path, got {err:?}"
            );
            assert_eq!(
                ProbeClass::from_error(&err),
                expected_class,
                "{status} must read as {expected_class:?} through the probe classifier, got {err:?}"
            );
            if status == 429 {
                match &err {
                    ApiError::RateLimit { retry_after, .. } => assert_eq!(
                        retry_after,
                        &Some(std::time::Duration::from_secs(7)),
                        "the throttle's advice reaches the probe caller intact"
                    ),
                    other => panic!("429 must classify as RateLimit, got {other:?}"),
                }
            }
            handle.await.unwrap();
        }

        let err = client_at(&refused_url().await)
            .list_models()
            .await
            .expect_err("a dead endpoint must fail the listing, never an empty success");
        assert_eq!(
            err.code(),
            ErrorCode::HttpConnectionError,
            "no response means a transport failure: {err:?}"
        );
        assert_eq!(
            ProbeClass::from_error(&err),
            ProbeClass::Network,
            "an endpoint that never answered must read as Network, never as a credential problem: {err:?}"
        );
    }

    #[cfg(feature = "openai")]
    #[tokio::test]
    async fn the_ping_probe_classifies_the_same_three_ways() {
        use crate::api::ApiClient;
        use crate::api::probe::ProbeClass;

        for (status, expected_class) in [
            (401_u16, ProbeClass::Auth),
            (429, ProbeClass::RateLimited),
            (500, ProbeClass::Server),
        ] {
            let (url, handle) = serve_once(status, String::new(), b"nope".to_vec()).await;
            let err = client_at(&url)
                .ping()
                .await
                .expect_err("a failing endpoint must fail the ping");
            assert_eq!(
                ProbeClass::from_error(&err),
                expected_class,
                "{status} must reach the same probe class through ping as through any wire call, got {err:?}"
            );
            handle.await.unwrap();
        }

        let err = client_at(&refused_url().await)
            .ping()
            .await
            .expect_err("a refused connection must fail the ping as Network");
        assert_eq!(
            ProbeClass::from_error(&err),
            ProbeClass::Network,
            "the auth-vs-429-vs-network distinction must survive the probe path: {err:?}"
        );
    }

    #[cfg(feature = "openai")]
    #[tokio::test]
    async fn probe_failures_carry_the_response_forensics() {
        use crate::api::ApiClient;

        let (url, handle) = serve_once(
            401,
            "x-request-id: probe-req-1".to_string(),
            b"bad key".to_vec(),
        )
        .await;
        let err = client_at(&url)
            .ping()
            .await
            .expect_err("the rejection must surface as an error");
        assert_eq!(
            err.provider_meta().request_id.as_deref(),
            Some("probe-req-1"),
            "a probe rejection carries the id a support desk would ask for, exactly like a completion failure"
        );
        assert!(
            err.to_string().ends_with(" [req probe-req-1]"),
            "the id rides the human-readable diagnostic text: {err}"
        );
        handle.await.unwrap();
    }

    #[cfg(feature = "openai")]
    #[test]
    fn the_three_wire_classifiers_agree_on_every_status() {
        use crate::api::probe::ProbeClass;

        // Provider classification, the rate-limit telemetry vocabulary, and
        // the probe surface must read the same wire failure the same way —
        // a divergence would make a health report contradict its own
        // metrics. The sweep is exhaustive over the status band providers
        // answer probes with, not a sample of it, and it runs twice: once
        // over the classified shapes the clients build, once over the
        // plain-`Http` shape a hand-built or legacy error carries.
        for status in 400_u16..=529 {
            let error = classify_error_response_inner(status, String::new(), None);
            let probe = ProbeClass::from_error(&error);
            let wire = forensics::wire_failure_class(status);
            let expected = match wire {
                "auth" => ProbeClass::Auth,
                "rate_limit" => ProbeClass::RateLimited,
                "server" => ProbeClass::Server,
                // The telemetry's "other" bucket holds exactly the
                // answered refusals the probe surface calls Answered.
                _ if (400..500).contains(&status) => ProbeClass::Answered,
                _ => ProbeClass::Other,
            };
            assert_eq!(
                probe, expected,
                "status {status}: probe classified {probe:?} where telemetry says {wire:?}"
            );

            // The unclassified leg: a status riding a plain `Http` reads
            // by its family — the throttle statuses exception included,
            // because 429/503/529 spell "retry later" whoever carries
            // them. (401/403 answer here rather than as Auth on purpose:
            // the Auth *class* tracks the Auth *variant*, which only the
            // classifier builds — an unclassified 401 on the wire is the
            // endpoint refusing, exactly as any other answered 4xx.)
            let plain = ApiError::http_with_status(status, "swept");
            let plain_probe = ProbeClass::from_error(&plain);
            let plain_expected = match status {
                429 | 503 | 529 => ProbeClass::RateLimited,
                500..=599 => ProbeClass::Server,
                _ => ProbeClass::Answered,
            };
            assert_eq!(
                plain_probe, plain_expected,
                "status {status}: a plain Http leg classified {plain_probe:?}"
            );
        }

        // The throttle agreement is the one the vocabularies must never
        // lose: whether the status rode the typed variant or a plain
        // Http leg, "am I throttled?" answers the same way everywhere.
        for status in [429_u16, 503, 529] {
            let plain = ApiError::http_with_status(status, "throttled");
            assert_eq!(
                plain.is_rate_limited(),
                matches!(ProbeClass::from_error(&plain), ProbeClass::RateLimited),
                "status {status}: is_rate_limited and ProbeClass disagree on a plain Http leg"
            );
            let typed = classify_error_response_inner(status, String::new(), None);
            assert!(
                typed.is_rate_limited()
                    && matches!(ProbeClass::from_error(&typed), ProbeClass::RateLimited),
                "status {status}: the typed throttle shape must agree with itself"
            );
        }
    }
}
