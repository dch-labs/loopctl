//! OpenAI-compatible API client.
//!
//! Works with any provider that implements the OpenAI Chat Completions
//! API with streaming: OpenAI itself, `DeepSeek`, `Grok`, Ollama (via
//! the `ollama()` constructor in the parent module), vLLM, LM Studio,
//! NVIDIA NIM, etc.
//!
//! # Construction
//!
//! ```rust,ignore
//! // ignore — constructing the client reads its credential from the environment
//! use loopctl::provider::OpenAiClient;
//!
//! // From environment (OPENAI_API_KEY, optional OPENAI_BASE_URL):
//! let client = OpenAiClient::from_env()?;
//!
//! // Explicit:
//! let client = OpenAiClient::builder()
//!     .with_api_key("sk-...")
//!     .with_base_url("https://api.deepseek.com/v1")
//!     .with_model("deepseek-chat")
//!     .build()?;
//! ```

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use futures::stream::Stream;
use serde::Deserialize;
use serde_json::Value;

use crate::api::ApiClient;
use crate::api::error::ApiError;
use crate::message::{Message, MessagePart, Role};
use crate::stream::{
    DeltaPart, IndexedDelta, MessageDelta, MessageDeltaPayload, MessageMetadata, MessageStart,
    PartStart, StreamEvent, StreamStopReason, Usage,
};
use crate::structured::ToolConstraint;
use crate::structured::tighten_json_schema;
use crate::tool::ToolSchema;
use crate::tool::provider::ProviderToolDefinition;
use crate::transport::{Header, HttpTransport, TransportRequest, TransportResponse};

/// Default OpenAI chat-completions endpoint used when a builder sets none.
///
/// Compatible servers (`Ollama`, `vLLM`, `DeepSeek`, …) override it with
/// [`with_base_url`](OpenAiClientBuilder::with_base_url).
const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// Model served when a builder or environment names none.
///
/// Override with [`with_model`](OpenAiClientBuilder::with_model) or the
/// provider profile constructors that seed their own default.
const DEFAULT_MODEL: &str = "gpt-4o";

/// Sentinel terminating an OpenAI server-sent-event stream.
///
/// The stream ends on this data line rather than a close frame; the
/// reader treats it as end-of-stream.
const SSE_DONE: &str = "[DONE]";

/// Delta slot carrying answer text.
///
/// OpenAI streams choices positionally; answer text rides the first
/// choice's delta.
const TEXT_PART_INDEX: usize = 0;

/// Delta slot carrying reasoning text when the model emits it.
///
/// A distinct index from the text lane; wire tool-call indices can
/// still collide with it, so an open lane is closed with an addressed
/// stop before any tool part opens. An absent field simply yields no
/// thinking deltas, and the lanes interleave in any order.
const THINKING_PART_INDEX: usize = 1;

/// The reasoning lane's think-close boundary marker.
///
/// The tag pass-through servers of the Qwen/DeepSeek serving family
/// leave this marker inside `reasoning_content` when their parser
/// hands the whole generation to the reasoning field: everything
/// before the first occurrence is reasoning, everything after is
/// content, and the tag itself is a boundary, never stored text. A
/// generation with no occurrence is all reasoning; a second occurrence
/// after the first is inert literal text.
const THINK_CLOSE_TAG: &str = "</think>";

/// Proper prefixes of [`THINK_CLOSE_TAG`], longest first.
///
/// The streaming boundary check holds back a reasoning suffix that
/// could still grow into the tag across a delta boundary; matching
/// against this table (never slicing the tag at runtime) keeps the
/// hold-back arithmetic literal and indexing-free.
const THINK_CLOSE_PREFIXES: [&str; 7] = ["</think", "</thin", "</thi", "</th", "</t", "</", "<"];

/// The length of the suffix of `text` that could still grow into
/// [`THINK_CLOSE_TAG`], in bytes.
///
/// Zero unless the text ends with a proper prefix of the tag — the
/// longest such suffix wins, so a fragment ending mid-tag holds back
/// exactly the ambiguous bytes and emits the rest. Byte comparison of
/// the ASCII tag against the text's tail is exact; the returned length
/// never splits the held region at a non-tag position.
fn held_tag_prefix_len(text: &str) -> usize {
    THINK_CLOSE_PREFIXES
        .iter()
        .find(|prefix| text.ends_with(*prefix))
        .map_or(0, |prefix| prefix.len())
}

/// Split reasoning text at its first [`THINK_CLOSE_TAG`] occurrence.
///
/// The non-streaming half of the boundary: `Some((before, after))`
/// names the split with the tag itself removed, while `None` means the
/// text carries no boundary and is all reasoning. Only the first
/// occurrence splits — a second tag in the content suffix stays
/// literal text.
fn split_reasoning_at_close(text: &str) -> Option<(&str, &str)> {
    let index = text.find(THINK_CLOSE_TAG)?;
    let (before, rest) = text.split_at(index);
    let after = rest.split_at(THINK_CLOSE_TAG.len()).1;
    Some((before, after))
}

/// The metadata probes' shared per-request deadline, documented on
/// [`super::PROBE_TIMEOUT`] alongside the discovery probes that share
/// it.
use super::PROBE_TIMEOUT;

/// The per-model state of a context-window probe.
///
/// Distinguishes "never asked" from "asked and the endpoint disclosed
/// nothing" — the second must cache too, or a silent server is
/// re-probed on every consultation.
enum ProbeCache {
    /// No probe has resolved for the current model yet.
    ///
    /// The next consultation probes; every other state serves from
    /// the cache instead.
    Unprobed,

    /// The probe resolved; this is the disclosed window.
    ///
    /// Repeated consultations return this value without touching the
    /// network again until the model changes.
    Disclosed(u64),

    /// The probe ran and no endpoint disclosed a window.
    ///
    /// Cached like a disclosure so a silent server is not re-asked on
    /// every consultation; the caller's declared window stands.
    Nothing,
}

/// An OpenAI-compatible chat completions client with streaming support.
///
/// Implements [`ApiClient`] by translating between the framework's
/// [`StreamEvent`] protocol and the OpenAI Chat Completions SSE format.
///
/// Works with any OpenAI-compatible endpoint. Use a custom `base_url`
/// to target `DeepSeek`, `Grok`, Ollama, `vLLM`, or other compatible APIs.
pub struct OpenAiClient {
    /// The transport every request is sent through.
    ///
    /// The reqwest carrier over the configured client unless a host
    /// installed its own with
    /// [`with_transport`](OpenAiClientBuilder::with_transport); created once
    /// at build time and shared by every request, so the connection pool
    /// underneath is reused.
    transport: Arc<dyn HttpTransport>,

    /// The host's wire tap, installed with
    /// [`with_wire_tap`](OpenAiClientBuilder::with_wire_tap) under the
    /// `wire-tap` feature; `None` sends and reads as the client always has.
    #[cfg(feature = "wire-tap")]
    wire_tap: Option<std::sync::Arc<dyn super::wire::WireTap>>,

    /// The API key used for authentication.
    ///
    /// Sent as the `Authorization: Bearer <key>` header on every request.
    /// Set via [`OpenAiClientBuilder::api_key`].
    api_key: String,

    /// The base URL for API requests.
    ///
    /// The chat-completions endpoint is `{base_url}/chat/completions`.
    /// Defaults to `https://api.openai.com/v1`; override for
    /// `DeepSeek`, `Grok`, `Ollama`, `vLLM`, or other compatible endpoints.
    base_url: String,

    /// The current model identifier, stored behind a mutex for runtime
    /// hot-swapping.
    ///
    /// Changed via [`ApiClient::set_model`] (host-initiated swaps) or
    /// overridden per request via
    /// [`RequestOptions::model`](crate::structured::RequestOptions::model)
    /// — the channel the fallback machinery routes through, leaving the
    /// client itself untouched.
    model: std::sync::Mutex<String>,

    /// Whether to request `stream_options.include_usage` on streaming requests.
    ///
    /// Defaults to `true` (real OpenAI supports it). Disabled for
    /// OpenAI-compatible servers that reject the parameter via
    /// [`OpenAiClientBuilder::with_stream_usage`].
    stream_usage: bool,

    /// The client-level thinking-effort default.
    ///
    /// `None` (the default) sends no reasoning parameter; when set, the
    /// level rides every request's `reasoning_effort` unless the request
    /// carries its own
    /// [`RequestOptions::effort`](crate::structured::RequestOptions::effort).
    /// Set via [`OpenAiClientBuilder::thinking_effort`].
    thinking_effort: Option<crate::structured::ThinkingEffort>,

    /// The completion budget sent as `max_tokens` on every request.
    ///
    /// `None` (the default) omits the field entirely, leaving the
    /// provider's server default as the only bound on generation
    /// length. When set, every request carries the value verbatim on
    /// both the streaming and non-streaming bodies — the host's bound
    /// on worst-case output. Set via
    /// [`OpenAiClientBuilder::with_max_tokens`].
    max_tokens: Option<u32>,

    /// The `presence_penalty` sampling knob sent on every request.
    ///
    /// `None` (the default) omits the field; when set, the value rides
    /// every request. Positive values penalize tokens by whether they
    /// already appeared, pushing the model toward new topics — the
    /// standard softening knob against repetition attractors. Set via
    /// [`OpenAiClientBuilder::with_presence_penalty`].
    presence_penalty: Option<f32>,

    /// The `frequency_penalty` sampling knob sent on every request.
    ///
    /// `None` (the default) omits the field; when set, the value rides
    /// every request. Positive values penalize tokens by how often they
    /// already appeared, scaling with repetition count. Set via
    /// [`OpenAiClientBuilder::with_frequency_penalty`].
    frequency_penalty: Option<f32>,

    /// Whether prior-turn reasoning is replayed on outgoing requests.
    ///
    /// Off by default: requests are byte-identical to a client that
    /// never saw reasoning. When on, each history
    /// [`MessagePart::Thinking`] rides back joined, in part order, as
    /// the assistant message's `reasoning_content` field — the field
    /// `GLM` round-trips natively; `DeepSeek` documents the input lane
    /// only as a Beta prefix-completion feature (`prefix: true` on the
    /// last assistant message), so the field reaches it best-effort,
    /// not as a guaranteed round-trip. The dialect's fidelity is
    /// text-only: a thinking part's `signature` and `redacted`
    /// payloads are other dialects' continuity tokens and never ride
    /// this wire (only the text does), and o-series models on the
    /// Chat Completions wire surface reasoning as usage token counts
    /// alone — no content, no item ids, nothing to capture or replay;
    /// the reasoning-item ids and encrypted reasoning of the Responses
    /// API belong to a wire this client does not speak.
    replay_reasoning: bool,

    /// The cached context-window probe answer for the current model.
    ///
    /// [`ProbeCache::Unprobed`] until the first probe resolves;
    /// [`ProbeCache::Nothing`] records a probe that answered nothing,
    /// so the probe runs at most once per model — a silent endpoint is
    /// not re-asked on every run. [`ApiClient::set_model`] clears the
    /// cache, because the Ollama-shaped answer is per-model.
    context_window_probe: std::sync::Mutex<ProbeCache>,

    /// The rate-limit snapshot from the most recent response.
    ///
    /// Advisory state refreshed per response by
    /// [`post_json_checked`](super::post_json_checked); read through
    /// [`last_rate_limit`](Self::last_rate_limit). A clone of this slot
    /// rides each streaming task so a stream's response updates the
    /// accessor on the client itself.
    rate_limit: super::RateLimitSlot,
}

impl OpenAiClient {
    /// Create a builder for configuring an [`OpenAiClient`].
    ///
    /// Returns an [`OpenAiClientBuilder`] with sensible defaults. The only
    /// required field is `api_key`; everything else has a production-ready
    /// default. Call `.with_api_key(...).build()` to finish, or chain additional
    /// setters for custom configuration.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use loopctl::provider::OpenAiClient;
    ///
    /// let client = OpenAiClient::builder()
    ///     .with_api_key("sk-...")
    ///     .with_model("gpt-4o")
    ///     .build()
    /// .unwrap();
    /// ```
    #[must_use]
    pub fn builder() -> OpenAiClientBuilder {
        OpenAiClientBuilder::default()
    }

    /// Forward the client's completion and sampling knobs onto a body.
    ///
    /// The single seam every request-build site threads
    /// [`max_tokens`](OpenAiClientBuilder::with_max_tokens),
    /// [`presence_penalty`](OpenAiClientBuilder::with_presence_penalty),
    /// and [`frequency_penalty`](OpenAiClientBuilder::with_frequency_penalty)
    /// through — unset knobs stay `None` and omit their wire fields, so
    /// a client built without them serializes byte-identically to one
    /// that never knew the knobs existed.
    fn with_completion_knobs(&self, body: RequestBody) -> RequestBody {
        body.with_max_tokens(self.max_tokens)
            .with_presence_penalty(self.presence_penalty)
            .with_frequency_penalty(self.frequency_penalty)
    }

    /// The rate-limit snapshot from the most recent response, if the
    /// provider sent one.
    ///
    /// Advisory only, refreshed per response — including failed ones, so
    /// a 429's `x-ratelimit-remaining` is readable right after the error
    /// — and cleared to `None` by the next response that reports no
    /// family. `None` is **unreported**, never a measured zero: a local
    /// server that sends no rate-limit headers leaves this `None` forever
    /// and that is the normal, healthy shape. See
    /// [`RateLimitSnapshot`](crate::api::error::RateLimitSnapshot) for
    /// why the values are verbatim strings.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use loopctl::provider::OpenAiClient;
    ///
    /// let client = OpenAiClient::builder()
    ///     .with_api_key("sk-test")
    ///     .build()
    ///     .expect("the builder needs only static fields");
    /// // Before any response: unreported — None, never a zero figure.
    /// assert!(client.last_rate_limit().is_none());
    /// ```
    #[must_use]
    pub fn last_rate_limit(&self) -> Option<crate::api::error::RateLimitSnapshot> {
        self.rate_limit.last()
    }

    /// Create a client from environment variables.
    ///
    /// Reads the following variables:
    ///
    /// - `OPENAI_API_KEY` (or `API_KEY`) — **required**. The API key for
    ///   authentication.
    /// - `OPENAI_BASE_URL` (or `BASE_URL`) — optional. Defaults to
    ///   `https://api.openai.com/v1`. Override for OpenAI-compatible endpoints.
    /// - `OPENAI_MODEL` (or `MODEL`) — optional. Defaults to `gpt-4o`.
    ///
    /// This is a convenience constructor that delegates to
    /// [`builder`](Self::builder) with the env vars as setter arguments.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if no API key is found.
    pub fn from_env() -> Result<Self, ApiError> {
        let api_key = std::env::var("OPENAI_API_KEY")
            .or_else(|_| std::env::var("API_KEY"))
            .map_err(|_| ApiError::auth_invalid_key("OPENAI_API_KEY not set"))?;

        let base_url = std::env::var("OPENAI_BASE_URL")
            .or_else(|_| std::env::var("BASE_URL"))
            .unwrap_or_else(|_| DEFAULT_BASE_URL.into());

        let model = std::env::var("OPENAI_MODEL")
            .or_else(|_| std::env::var("MODEL"))
            .unwrap_or_else(|_| DEFAULT_MODEL.into());

        Self::builder()
            .with_api_key(api_key)
            .with_base_url(base_url)
            .with_model(model)
            .build()
    }

    /// Build the full URL for the OpenAI chat-completions endpoint.
    ///
    /// Appends `/chat/completions` to the client's `base_url`. All four
    /// `ApiClient` methods (`stream_messages`, `create_message`, and their
    /// `*_with_options` variants) POST to this URL.
    fn completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    /// Build a typed [`NonStreamingResponse`] from OpenAI's native JSON.
    ///
    /// Reads `choices[0].message` into [`MessagePart`]s: a non-empty
    /// `reasoning_content` string splits at its first
    /// [`THINK_CLOSE_TAG`](self) occurrence — the pre-tag text becomes a
    /// [`MessagePart::Thinking`] part (absent when the tag leads) and
    /// the post-tag text joins the visible content ahead of the
    /// `content` string — or, with no occurrence, becomes one
    /// [`MessagePart::Thinking`] part ahead of the visible text (the
    /// non-streaming capture half of reasoning replay); the `content`
    /// string becomes a [`MessagePart::Text`] part (skipped when
    /// `null`), and each entry
    /// in `tool_calls` becomes a [`MessagePart::ToolCall`] with its
    /// `function.arguments` JSON-string parsed into a [`Value`], and each
    /// entry in `annotations` — the citations a web-search turn attaches to
    /// the message — a [`MessagePart::ProviderEvent`] after the content,
    /// by the annotation's own `type`.
    /// Maps `choices[0].finish_reason` to a [`StreamStopReason`] using the
    /// same mapping the streaming emitter applies (`"tool_calls"` →
    /// `ToolCall`, `"length"` → `MaxTokens`, anything else via
    /// [`StreamStopReason::from_api_str`], defaulting to `EndTurn`). Reads
    /// `usage.prompt_tokens` / `usage.completion_tokens` into [`Usage`],
    /// returning `None` when the object is absent or all-zero. Missing or
    /// empty `function.arguments` default to `{}`; non-empty arguments that
    /// fail to parse as JSON return an error.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if a tool call's `function.arguments` is present,
    /// non-empty, and not valid JSON.
    fn build_response(raw: &Value) -> Result<crate::api::NonStreamingResponse, ApiError> {
        let choice = raw.get("choices").and_then(|c| c.get(0));
        let message = choice.and_then(|c| c.get("message"));
        let mut parts: Vec<MessagePart> = Vec::new();
        if let Some(msg) = message {
            let mut leading_content = String::new();
            if let Some(reasoning) = msg.get("reasoning_content").and_then(|r| r.as_str())
                && !reasoning.is_empty()
            {
                match split_reasoning_at_close(reasoning) {
                    Some((before, after)) => {
                        if !before.is_empty() {
                            parts.push(MessagePart::Thinking {
                                text: before.to_string(),
                                signature: None,
                                redacted: None,
                            });
                        }
                        leading_content = after.to_string();
                    }
                    None => parts.push(MessagePart::Thinking {
                        text: reasoning.to_string(),
                        signature: None,
                        redacted: None,
                    }),
                }
            }
            let content = msg.get("content").and_then(|t| t.as_str());
            if !leading_content.is_empty() {
                if let Some(text) = content {
                    leading_content.push_str(text);
                }
                parts.push(MessagePart::text(leading_content));
            } else if let Some(text) = content {
                parts.push(MessagePart::text(text));
            }
            if let Some(tool_calls) = msg.get("tool_calls").and_then(|t| t.as_array()) {
                for tc in tool_calls {
                    let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    let function = tc.get("function");
                    let name = function
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let input = match function
                        .and_then(|f| f.get("arguments"))
                        .and_then(|a| a.as_str())
                    {
                        None | Some("") => serde_json::json!({}),
                        Some(s) => serde_json::from_str::<Value>(s).map_err(|e| {
                            ApiError::http(format!("tool_call arguments is not valid JSON: {e}"))
                        })?,
                    };
                    parts.push(MessagePart::tool_call(id, name, input));
                }
            }
            for annotation in msg
                .get("annotations")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|annotation| annotation.is_object())
            {
                parts.push(provider_event_annotation(annotation));
            }
        }
        let reason = choice
            .and_then(|c| c.get("finish_reason"))
            .and_then(|r| r.as_str())
            .unwrap_or("stop");
        let stop_reason = match reason {
            "tool_calls" => StreamStopReason::ToolCall,
            "length" => StreamStopReason::MaxTokens,
            other => StreamStopReason::from_api_str(other).unwrap_or(StreamStopReason::EndTurn),
        };
        let usage = raw
            .get("usage")
            .and_then(|u| OpenAiUsage::deserialize(u).ok())
            .map(|u| Usage::from(&u))
            .filter(|u| u.input_tokens > 0 || u.output_tokens > 0);
        Ok(crate::api::NonStreamingResponse {
            message: Message::new(Role::Assistant, parts),
            stop_reason,
            usage,
        })
    }

    /// The client's wire slot: the tap the host installed, or none.
    ///
    /// Every exchange the client opens draws its tap from here, so one
    /// installed tap sees every request the client makes; with none
    /// installed the slot is empty and each exchange reports nothing. The
    /// `wire-tap` feature off compiles the slot to the empty shape.
    #[cfg_attr(not(feature = "wire-tap"), allow(clippy::unused_self))]
    fn wire_slot(&self) -> super::wire::WireSlot {
        #[cfg(feature = "wire-tap")]
        return super::wire::WireSlot::new(self.wire_tap.clone());
        #[cfg(not(feature = "wire-tap"))]
        super::wire::WireSlot::default()
    }

    /// Send a POST request to the chat-completions endpoint.
    ///
    /// Shared by both [`ApiClient::stream_messages`] and
    /// [`ApiClient::create_message`]. Delegates to
    /// [`post_json_checked`](super::post_json_checked), which classifies
    /// non-success responses (auth rejections, rate limits with their
    /// server-advised delay) into structured [`ApiError`] variants and
    /// reads the forensics headers (request id, rate-limit family) from
    /// every response into `rate_limit` when given.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if the request fails or the server
    /// responds with a non-success status code.
    async fn post_completions(
        transport: &dyn HttpTransport,
        url: &str,
        api_key: &str,
        body: &Value,
        rate_limit: Option<&super::RateLimitSlot>,
        wire: &super::wire::WireSlot,
    ) -> Result<(TransportResponse, super::wire::WireTapExchange), ApiError> {
        let bearer = bearer_header(api_key)?;
        super::post_json_checked(transport, url, vec![bearer], body, rate_limit, wire).await
    }

    /// The server root the metadata probes address.
    ///
    /// The chat-completions base URL carries a version segment
    /// (`/v1`, and shared deployments may use `/v1beta`); llama.cpp's
    /// `/props` and Ollama's `/api/show` sit above it, at the server
    /// root.
    fn probe_root(&self) -> String {
        let trimmed = self.base_url.trim_end_matches('/');
        match trimmed.rsplit_once('/') {
            Some((root, last)) if is_version_segment(last) => root.to_string(),
            _ => trimmed.to_string(),
        }
    }

    /// Resolve the deployment's context window from server metadata.
    ///
    /// Tries the llama.cpp family's `/props` first, then Ollama's
    /// `/api/show` for the current model; the first endpoint that
    /// answers a usable window wins, and a failed or absent answer is
    /// `None` — the caller's declared window then stands. Both probes
    /// reuse the client's pooled HTTP layer under their own short total
    /// deadline ([`PROBE_TIMEOUT`]), and the answer caches for the
    /// current model: a probe that started under a model a hot-swap
    /// replaced returns its value to its own caller but does not
    /// poison the cache.
    async fn probe_context_window(&self) -> Option<u64> {
        {
            let cache = crate::error::recover_guard(self.context_window_probe.lock());
            match *cache {
                ProbeCache::Unprobed => {}
                ProbeCache::Disclosed(window) => return Some(window),
                ProbeCache::Nothing => return None,
            }
        }
        let probed_model = self.model();
        let probed = self.fetch_context_window().await;
        let mut cache = crate::error::recover_guard(self.context_window_probe.lock());
        if matches!(*cache, ProbeCache::Unprobed) && self.model() == probed_model {
            *cache = match probed {
                Some(window) => ProbeCache::Disclosed(window),
                None => ProbeCache::Nothing,
            };
        }
        probed
    }

    /// Ask each metadata endpoint in turn for a context window.
    ///
    /// Every failure is soft: an endpoint that errors, times out, or
    /// answers nothing contributes `None` (and one probe-failure
    /// metric), and the next endpoint is tried.
    async fn fetch_context_window(&self) -> Option<u64> {
        let root = self.probe_root();
        if let Some(window) = self.probe_llama_cpp_props(&root).await {
            return Some(window);
        }
        self.probe_ollama_show(&root).await
    }

    /// Read the llama.cpp family's `/props` document.
    ///
    /// `default_generation_settings.n_ctx` is the server's total KV
    /// budget; under `--parallel` it is split across `total_slots`
    /// slots, and the per-slot allocation — `n_ctx / total_slots` —
    /// is what any single request must fit.
    async fn probe_llama_cpp_props(&self, root: &str) -> Option<u64> {
        let url = format!("{root}/props");
        let mut request = TransportRequest::get(&url, vec![bearer_header(&self.api_key).ok()?]);
        request.deadline = Some(PROBE_TIMEOUT);
        let mut exchange = self.wire_slot().begin(&request);
        let response = self.probe_request(request, &mut exchange).await?;
        let value = self.probe_document(response, &mut exchange).await?;
        let n_ctx = value
            .get("default_generation_settings")
            .and_then(|settings| settings.get("n_ctx"))
            .and_then(Value::as_u64)?;
        let slots = value
            .get("total_slots")
            .and_then(Value::as_u64)
            .filter(|slots| *slots > 0)
            .unwrap_or(1);
        let window = n_ctx.checked_div(slots)?;
        (window > 0).then_some(window)
    }

    /// Read Ollama's `/api/show` answer for the current model.
    ///
    /// The request carries the model name (Ollama's show endpoint is a
    /// POST), and the context length is matched by key suffix: real
    /// Ollama keys it by architecture (`llama.context_length`), so a
    /// literal `context_length` lookup would always miss.
    async fn probe_ollama_show(&self, root: &str) -> Option<u64> {
        let url = format!("{root}/api/show");
        let model = self.model();
        let payload = serde_json::json!({ "model": model });
        let mut request =
            TransportRequest::post_json(&url, vec![bearer_header(&self.api_key).ok()?], &payload)
                .ok()?;
        request.deadline = Some(PROBE_TIMEOUT);
        let mut exchange = self.wire_slot().begin(&request);
        let response = self.probe_request(request, &mut exchange).await?;
        let value = self.probe_document(response, &mut exchange).await?;
        let info = value.get("model_info")?.as_object()?;
        info.iter()
            .filter(|(key, _)| {
                key.as_str() == "context_length" || key.as_str().ends_with(".context_length")
            })
            .filter_map(|(_, entry)| entry.as_u64())
            .find(|length| *length > 0)
    }

    /// Run one probe request, mapping failure to `None` plus a metric.
    ///
    /// The request carries the probe's own total deadline
    /// ([`PROBE_TIMEOUT`]) regardless of the client's configured
    /// timeouts — a wedged metadata endpoint must not stall a run's
    /// start on the conversational read timeout. The request builder
    /// is supplied lazily so the payload (and its borrows) is
    /// constructed only when the request actually runs. A success leaves
    /// the exchange open for the caller's body read, so that read is
    /// reported before the exchange ends; a failure ends it here.
    async fn probe_request(
        &self,
        request: TransportRequest,
        exchange: &mut super::wire::WireTapExchange,
    ) -> Option<TransportResponse> {
        match self.transport.send(request).await {
            Ok(response) if response.is_success() => {
                exchange.on_response(response.status, &response.headers);
                Some(response)
            }
            Ok(response) => {
                let status = response.status;
                Self::emit_probe_failure("http", status);
                exchange.on_response(status, &response.headers);
                drop(
                    exchange
                        .report_error(ApiError::http(format!("probe refused with HTTP {status}"))),
                );
                None
            }
            Err(error) => {
                let kind = if super::transport::is_timeout(&error) {
                    "timeout"
                } else {
                    "http"
                };
                Self::emit_probe_failure(kind, 0);
                drop(exchange.report_error(ApiError::http(format!(
                    "probe transport failure ({kind}): {}",
                    super::transport::failure_text(&error)
                ))));
                None
            }
        }
    }

    /// Read and parse a probe response's body, mapping failure to `None`.
    ///
    /// The text of a successful probe response, read through the
    /// crate's bounded-body control (the same ceiling the completion
    /// paths enforce) so a hostile or malfunctioning endpoint cannot
    /// exhaust memory with an oversized metadata document; a read
    /// failure — an over-cap body included — counts as an http-shaped
    /// probe failure and contributes nothing. The bytes reach the
    /// exchange before the parse, so a host's tap sees the document the
    /// probe read, and the exchange ends here — completed when the body
    /// parsed, failed when it did not.
    async fn probe_document(
        &self,
        response: TransportResponse,
        exchange: &mut super::wire::WireTapExchange,
    ) -> Option<Value> {
        let Ok(bytes) = super::read_bounded_body(response).await else {
            Self::emit_probe_failure("http", 0);
            drop(exchange.report_error(ApiError::http("probe body could not be read")));
            return None;
        };
        exchange.on_chunk("", &bytes);
        let body = String::from_utf8_lossy(&bytes);
        let value = Self::probe_json(&body);
        if value.is_some() {
            std::mem::take(exchange).end_ok();
        } else {
            drop(exchange.report_error(ApiError::http("probe body is not JSON")));
        }
        value
    }

    /// Parse a probe body as JSON, mapping a parse failure to `None`.
    ///
    /// A body that is not valid JSON is a parse-shaped probe failure
    /// — the endpoint answered, but not with a document to read. An
    /// associated function because it reads no client state.
    fn probe_json(body: &str) -> Option<Value> {
        if let Ok(value) = serde_json::from_str(body) {
            return Some(value);
        }
        Self::emit_probe_failure("parse", 0);
        None
    }

    /// Emit the probe-failure counter for one failed attempt.
    ///
    /// A failure here is informational only — the provider declined
    /// to disclose — never an error the caller sees. An associated
    /// function because it reads no client state.
    fn emit_probe_failure(kind: &'static str, status: u16) {
        tracing::debug!(
            target: "loopctl::metrics",
            metric = "loopctl.context.probe.failures",
            kind,
            status,
            "context-window probe attempt failed"
        );
    }

    /// GET the OpenAI-spelling model listing, credentials applied.
    ///
    /// `{base_url}/models` under the shared probe transport — the
    /// probe deadline, the rate-limit slot recording, and the full
    /// failure classification (auth / throttle / server keep their
    /// variants and forensics) come from
    /// [`get_checked`](super::get_checked), so a listing failure reads
    /// exactly like a completion failure off the same endpoint.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::auth_invalid_key`] when the key cannot form
    /// a header value, [`ApiError::http`] on transport failure or probe
    /// deadline, or the classified variant for a non-success status.
    async fn fetch_model_listing(
        &self,
    ) -> Result<(TransportResponse, super::wire::WireTapExchange), ApiError> {
        let bearer = bearer_header(&self.api_key)?;
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        super::get_checked(
            self.transport.as_ref(),
            &url,
            vec![bearer],
            Some(&self.rate_limit),
            &self.wire_slot(),
        )
        .await
    }

    /// GET Ollama's `/api/tags` and hand back the answered response.
    ///
    /// The fallback spelling of the listing for the OpenAI-compatible
    /// endpoints Ollama serves: entries carry `name`, `modified_at`,
    /// and a weight `size` instead of OpenAI's `id`/`created`/`owned_by`,
    /// and sit at the server root (the same address the context-window
    /// probes use) because Ollama has no `/v1` prefix on its native
    /// API. The response travels unparsed so the liveness probe can
    /// read its headers — `parse_ollama_tags` and
    /// [`read_listing_json`](Self::read_listing_json) do the reading at
    /// the use site.
    ///
    /// # Errors
    ///
    /// Returns the [`get_checked`](super::get_checked) failure for the
    /// tags route: an [`ApiError::Auth`] for a non-ASCII key, an
    /// [`ApiError::http`] on transport failure or probe deadline, or the
    /// classified variant for a non-success status.
    async fn fetch_ollama_tags(
        &self,
    ) -> Result<(TransportResponse, super::wire::WireTapExchange), ApiError> {
        let bearer = bearer_header(&self.api_key)?;
        let url = format!("{}/api/tags", self.probe_root());
        super::get_checked(
            self.transport.as_ref(),
            &url,
            vec![bearer],
            Some(&self.rate_limit),
            &self.wire_slot(),
        )
        .await
    }

    /// Read an answered listing response into the catalog its route
    /// promises.
    ///
    /// The shared reading step behind both listing spellings — the
    /// failure text is identical whichever route produced the response,
    /// so it names the listing the caller asked about, never one
    /// spelling's route over the other's. The exchange stays open through
    /// the catalog's own validation, so a document that decodes but is not
    /// the catalog this route serves fails the exchange like a body that
    /// does not decode, while a valid empty catalog completes it.
    ///
    /// # Errors
    ///
    /// [`ApiError::http`] when the answered body cannot be read,
    /// [`ApiError::Json`] when it is not a JSON document, and whatever
    /// `parse` reports when the document is not the expected catalog.
    async fn read_listing_json<T>(
        &self,
        response: TransportResponse,
        mut exchange: super::wire::WireTapExchange,
        parse: fn(&Value) -> Result<T, ApiError>,
    ) -> Result<T, ApiError> {
        let body = match super::read_bounded_body(response).await {
            Ok(body) => body,
            Err(error) => return Err(exchange.fail(error)),
        };
        exchange.on_chunk("", &body);
        let value =
            serde_json::from_slice(&body).map_err(|error| exchange.report_error(error.into()))?;
        let catalog = parse(&value).map_err(|error| exchange.report_error(error))?;
        exchange.end_ok();
        Ok(catalog)
    }

    /// Map an OpenAI `/models` document to listing entries.
    ///
    /// `data[].id` becomes the usable id, `owned_by` the operator, and
    /// `created` the creation stamp **verbatim** — servers spell it as
    /// an epoch integer or an ISO string depending on lineage, and
    /// guessing a unit is worse than handing the caller the text. An
    /// entry without a usable id — absent, blank, or whitespace — is
    /// skipped, not guessed: `set_model` would refuse such an id, so a
    /// listing that carried one would be selling an unusable choice.
    /// Each entry's
    /// metadata is the curated opinion where one exists
    /// ([`curated_model_metadata`](crate::api::probe::curated_model_metadata)),
    /// unreported elsewhere — this endpoint discloses no capabilities.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::api`] when the answered body carries no
    /// `data` array — a document that never spoke of models is a
    /// failure, never an empty catalog.
    ///
    /// [`curated_model_metadata`]: crate::api::probe::curated_model_metadata
    fn parse_openai_models(value: &Value) -> Result<Vec<crate::api::probe::ModelInfo>, ApiError> {
        use crate::api::probe::ModelInfo;
        let entries = super::listing_entries(value, &["data"], "model listing")?;
        Ok(entries
            .iter()
            .filter_map(|entry| {
                let id = entry.get("id").and_then(Value::as_str)?;
                if id.trim().is_empty() {
                    return None;
                }
                let mut info = ModelInfo::new(id).with_metadata(Self::metadata_opinion(id));
                if let Some(owned) = entry.get("owned_by").and_then(Value::as_str) {
                    info = info.with_owned_by(owned);
                }
                match entry.get("created") {
                    Some(Value::String(stamp)) => info = info.with_created(stamp),
                    Some(stamp) if stamp.is_number() => {
                        info = info.with_created(stamp.to_string());
                    }
                    _ => {}
                }
                Some(info)
            })
            .collect())
    }

    /// Map Ollama's `/api/tags` document to listing entries.
    ///
    /// `models[].name` is the id the caller passes on a request
    /// (tag included — `llama3.1:latest` is what the wire wants),
    /// `modified_at` rides as the creation stamp verbatim, and the
    /// weight `size` lands in [`size_bytes`](crate::api::probe::ModelInfo::size_bytes)
    /// — the only listing that discloses one. An entry whose name is
    /// blank or whitespace is skipped, exactly as in
    /// [`parse_openai_models`](Self::parse_openai_models): an id the
    /// caller could never select is not a listing entry.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::api`] when the answered body carries no
    /// `models` array — a document that never spoke of models is a
    /// failure, never an empty catalog (the fallback path surfaces it
    /// rather than reporting an empty Ollama catalog).
    fn parse_ollama_tags(value: &Value) -> Result<Vec<crate::api::probe::ModelInfo>, ApiError> {
        use crate::api::probe::ModelInfo;
        let entries = super::listing_entries(value, &["models"], "Ollama tags listing")?;
        Ok(entries
            .iter()
            .filter_map(|entry| {
                let id = entry.get("name").and_then(Value::as_str)?;
                if id.trim().is_empty() {
                    return None;
                }
                let mut info = ModelInfo::new(id).with_metadata(Self::metadata_opinion(id));
                if let Some(stamp) = entry.get("modified_at").and_then(Value::as_str) {
                    info = info.with_created(stamp);
                }
                if let Some(size) = entry.get("size").and_then(Value::as_u64) {
                    info = info.with_size_bytes(size);
                }
                Some(info)
            })
            .collect())
    }

    /// The curated metadata opinion for a listing entry's id, if any.
    ///
    /// The listing endpoints this client speaks disclose no capability
    /// facts, so an entry's metadata is exactly the table's view of
    /// that id's family — or fully unreported.
    fn metadata_opinion(model: &str) -> crate::api::probe::ModelMetadata {
        crate::api::probe::curated_model_metadata(model)
            .unwrap_or_else(crate::api::probe::ModelMetadata::unreported)
    }
}

/// Whether a URL path segment is a version marker (`v1`, `v1beta`).
///
/// A `v` followed by at least one digit and any lowercase suffix —
/// the shape OpenAI-compatible and Gemini-style deployments hang
/// their API under. Anything else (`version`, a host name) is not a
/// version segment and stays part of the probe root.
fn is_version_segment(segment: &str) -> bool {
    let rest = segment.strip_prefix('v').unwrap_or("");
    let mut chars = rest.chars();
    chars.next().is_some_and(|first| first.is_ascii_digit())
}

/// The bearer `Authorization` header for `api_key`, marked sensitive.
///
/// The single construction site for the credential header the
/// completions path and both metadata probes send: the sensitivity
/// marker keeps the credential out of debug output and HTTP/2 header
/// indexing, exactly as [`post_json_checked`](super::post_json_checked)'s
/// contract requires of its callers.
///
/// # Errors
///
/// Returns [`ApiError::auth_invalid_key`] when the key cannot form a
/// header value (non-ASCII or control characters) — the same loud
/// failure the completions path has always raised.
fn bearer_header(api_key: &str) -> Result<Header, ApiError> {
    let bearer = format!("Bearer {api_key}");
    reqwest::header::HeaderValue::from_str(&bearer)
        .map_err(|e| ApiError::auth_invalid_key(format!("invalid bearer token: {e}")))?;
    Ok(Header::sensitive("authorization", bearer))
}

impl ApiClient for OpenAiClient {
    fn model(&self) -> String {
        crate::error::recover_guard(self.model.lock()).clone()
    }

    fn base_url(&self) -> String {
        self.base_url.clone()
    }

    fn supports_provider_tools(&self) -> bool {
        true
    }

    fn supports_model_override(&self) -> bool {
        true
    }

    fn set_model(&self, model: &str) -> bool {
        if model.trim().is_empty() {
            return false;
        }
        *crate::error::recover_guard(self.model.lock()) = model.to_string();
        *crate::error::recover_guard(self.context_window_probe.lock()) = ProbeCache::Unprobed;
        true
    }

    fn supports_tool_constraints(&self) -> bool {
        true
    }

    fn model_context_window(&self) -> Pin<Box<dyn Future<Output = Option<u64>> + Send + '_>> {
        Box::pin(async move { self.probe_context_window().await })
    }

    /// List models over `GET {base}/models`, falling back to Ollama's
    /// `GET /api/tags` on a genuine `404`.
    ///
    /// The fallback fires only when the OpenAI-style route is truly
    /// absent: an auth refusal or throttle on `/models` surfaces
    /// directly, because laundering a credential failure into "this
    /// server speaks Ollama instead" would send the caller hunting a
    /// URL while the real answer is a key. When the fallback is reached
    /// and fails too, the **original** 404 surfaces — it is the primary
    /// observation ("this server serves neither spelling") and carries
    /// the forensics the caller already trusts; the fallback's own
    /// failure has at that point narrated itself through the shared
    /// probe transport's wire-failure telemetry.
    fn list_models(
        &self,
    ) -> Pin<
        Box<dyn Future<Output = Result<Vec<crate::api::probe::ModelInfo>, ApiError>> + Send + '_>,
    > {
        Box::pin(async move {
            match self.fetch_model_listing().await {
                Ok((response, exchange)) => {
                    self.read_listing_json(response, exchange, Self::parse_openai_models)
                        .await
                }
                Err(err) if err.http_status() == Some(404) => {
                    match self.fetch_ollama_tags().await {
                        Ok((response, exchange)) => {
                            self.read_listing_json(response, exchange, Self::parse_ollama_tags)
                                .await
                        }
                        Err(_) => Err(err),
                    }
                }
                Err(err) => Err(err),
            }
        })
    }

    /// Liveness-probe the metadata route, sharing `list_models`' `404`
    /// fallback to Ollama's `/api/tags`.
    ///
    /// A server that lists through the fallback is live and listable,
    /// and the ping must not misread it as a wrong URL; a server that
    /// answers neither spelling gets the original refusal of the
    /// primary route, exactly as the listing reports it — the ping
    /// asks the same question the listing asks.
    fn ping(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<crate::api::probe::PingReport, ApiError>> + Send + '_>>
    {
        Box::pin(async move {
            let started = std::time::Instant::now();
            let (response, exchange) = match self.fetch_model_listing().await {
                Ok(fetched) => fetched,
                Err(err) if err.http_status() == Some(404) => {
                    match self.fetch_ollama_tags().await {
                        Ok(fetched) => fetched,
                        Err(_) => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            };
            let meta = crate::provider::forensics::capture_provider_meta(&response.headers);
            exchange.end_ok();
            let mut report = crate::api::probe::PingReport::new(started.elapsed());
            if let Some(rate_limit) = meta.rate_limit {
                report = report.with_rate_limit(rate_limit);
            }
            if let Some(request_id) = meta.request_id {
                report = report.with_request_id(request_id);
            }
            Ok(report)
        })
    }

    fn model_metadata(
        &self,
        model: &str,
    ) -> Pin<Box<dyn Future<Output = crate::api::probe::ModelMetadata> + Send + '_>> {
        let curated = crate::api::probe::curated_model_metadata(model);
        let about_current = self.model() == model;
        Box::pin(async move {
            let disclosed = if about_current {
                self.probe_context_window()
                    .await
                    .map(crate::api::probe::ModelMetadata::disclosed_context_window)
            } else {
                None
            };
            crate::api::probe::ModelMetadata::merged(disclosed.as_ref(), curated.as_ref())
        })
    }

    fn stream_messages(
        &self,
        request: &crate::api::StreamRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<StreamEvent, ApiError>> + Send + 'static>> {
        if let Err(error) = super::ensure_carried(
            &request.messages,
            "openai",
            super::CarriedMedia::ImagesAndDocuments,
        ) {
            return Box::pin(futures::stream::once(async move { Err(error) }));
        }
        let system = request.system.clone();
        let tools = request.tools.clone();
        let model = crate::error::recover_guard(self.model.lock()).clone();
        let body = self.with_completion_knobs(
            RequestBody::build(
                &model,
                &request.messages,
                system.as_deref(),
                tools.as_deref(),
                None,
                &ToolConstraint::None,
                self.replay_reasoning,
            )
            .with_stream_usage(self.stream_usage)
            .with_reasoning_effort(self.thinking_effort),
        );
        let url = self.completions_url();
        let api_key = self.api_key.clone();
        let transport = Arc::clone(&self.transport);
        let rate_limit = self.rate_limit.clone();
        let wire = self.wire_slot();

        Box::pin(async_stream::try_stream! {
            let (resp, mut exchange) = Self::post_completions(
                transport.as_ref(),
                &url,
                &api_key,
                &body.to_json(true),
                Some(&rate_limit),
                &wire,
            )
            .await?;
            let meta = crate::provider::forensics::capture_provider_meta(&resp.headers);
            let mut sse = SseReader::new(resp);
            let mut emitter = StreamEmitter::default();

            while let Some(data) = sse
                .next_openai_data()
                .await
                .map_err(|error| exchange.report_error(error.with_provider_meta(meta.clone())))?
            {
                exchange.on_chunk("", &sse.take_frame());
                let Some(chunk) = OpenAiChunk::parse(&data) else {
                    if let Some(err) = OpenAiStreamError::parse(&data) {
                        emitter.record_error(&err);
                        break;
                    }
                    continue;
                };
                emitter.process_chunk(&chunk);
                for ev in emitter.drain() {
                    yield ev;
                }
            }
            if sse.done_marker_seen() {
                emitter.mark_done();
            }
            let tail = sse.take_frame();
            if !tail.is_empty() {
                exchange.on_chunk("", &tail);
            }

            let finish = emitter
                .finish()
                .map_err(|error| exchange.report_error(error.with_provider_meta(meta.clone())))?;
            // The body is read to its end and decoded, so the exchange is
            // complete before its terminal events leave: a consumer that
            // stops at the MessageStop still sees it completed, never
            // cancelled.
            exchange.end_ok();
            for ev in finish {
                yield ev;
            }
        })
    }

    fn create_message(
        &self,
        request: &crate::api::StreamRequest,
    ) -> Pin<Box<dyn Future<Output = Result<crate::api::NonStreamingResponse, ApiError>> + Send + '_>>
    {
        if let Err(error) = super::ensure_carried(
            &request.messages,
            "openai",
            super::CarriedMedia::ImagesAndDocuments,
        ) {
            return Box::pin(async move { Err(error) });
        }
        let system = request.system.clone();
        let tools = request.tools.clone();
        let model = crate::error::recover_guard(self.model.lock()).clone();
        let body = self.with_completion_knobs(
            RequestBody::build(
                &model,
                &request.messages,
                system.as_deref(),
                tools.as_deref(),
                None,
                &ToolConstraint::None,
                self.replay_reasoning,
            )
            .with_reasoning_effort(self.thinking_effort),
        );
        let url = self.completions_url();

        Box::pin(async move {
            let (resp, mut exchange) = Self::post_completions(
                self.transport.as_ref(),
                &url,
                &self.api_key,
                &body.to_json(false),
                Some(&self.rate_limit),
                &self.wire_slot(),
            )
            .await?;
            let meta = crate::provider::forensics::capture_provider_meta(&resp.headers);
            let resp = match super::read_bounded_body(resp).await {
                Ok(resp) => resp,
                Err(error) => return Err(exchange.fail(error.with_provider_meta(meta.clone()))),
            };
            exchange.on_chunk("", &resp);
            let raw = serde_json::from_slice::<Value>(&resp).map_err(|e| {
                exchange.report_error(ApiError::http(e.to_string()).with_provider_meta(meta))
            })?;
            let response =
                Self::build_response(&raw).map_err(|error| exchange.report_error(error))?;
            exchange.end_ok();
            Ok(response)
        })
    }

    fn stream_messages_with_options(
        &self,
        request: &crate::api::StreamRequest,
        options: crate::structured::RequestOptions,
    ) -> Pin<Box<dyn Stream<Item = Result<StreamEvent, ApiError>> + Send + 'static>> {
        let web_search_options = match super::ensure_carried(
            &request.messages,
            "openai",
            super::CarriedMedia::ImagesAndDocuments,
        )
        .and_then(|()| encode_provider_tools(&options.provider_tools))
        {
            Ok(options) => options,
            Err(error) => return Box::pin(futures::stream::once(async move { Err(error) })),
        };
        let system = request.system.clone();
        let tools = request.tools.clone();
        let model = options
            .model
            .clone()
            .unwrap_or_else(|| crate::error::recover_guard(self.model.lock()).clone());
        let rf = options.response_format.as_ref();
        let body = self.with_completion_knobs(
            RequestBody::build(
                &model,
                &request.messages,
                system.as_deref(),
                tools.as_deref(),
                rf,
                &options.tool_constraint,
                self.replay_reasoning,
            )
            .with_stream_usage(self.stream_usage)
            .with_reasoning_effort(options.effort.or(self.thinking_effort))
            .with_web_search_options(web_search_options),
        );
        let url = self.completions_url();
        let api_key = self.api_key.clone();
        let transport = Arc::clone(&self.transport);
        let rate_limit = self.rate_limit.clone();
        let wire = self.wire_slot();

        Box::pin(async_stream::try_stream! {
            let (resp, mut exchange) = Self::post_completions(
                transport.as_ref(),
                &url,
                &api_key,
                &body.to_json(true),
                Some(&rate_limit),
                &wire,
            )
            .await?;
            let meta = crate::provider::forensics::capture_provider_meta(&resp.headers);
            let mut sse = SseReader::new(resp);
            let mut emitter = StreamEmitter::default();

            while let Some(data) = sse
                .next_openai_data()
                .await
                .map_err(|error| exchange.report_error(error.with_provider_meta(meta.clone())))?
            {
                exchange.on_chunk("", &sse.take_frame());
                let Some(chunk) = OpenAiChunk::parse(&data) else {
                    if let Some(err) = OpenAiStreamError::parse(&data) {
                        emitter.record_error(&err);
                        break;
                    }
                    continue;
                };
                emitter.process_chunk(&chunk);
                for ev in emitter.drain() {
                    yield ev;
                }
            }
            if sse.done_marker_seen() {
                emitter.mark_done();
            }
            let tail = sse.take_frame();
            if !tail.is_empty() {
                exchange.on_chunk("", &tail);
            }

            let finish = emitter
                .finish()
                .map_err(|error| exchange.report_error(error.with_provider_meta(meta.clone())))?;
            // The body is read to its end and decoded, so the exchange is
            // complete before its terminal events leave: a consumer that
            // stops at the MessageStop still sees it completed, never
            // cancelled.
            exchange.end_ok();
            for ev in finish {
                yield ev;
            }
        })
    }

    fn create_message_with_options(
        &self,
        request: &crate::api::StreamRequest,
        options: crate::structured::RequestOptions,
    ) -> Pin<Box<dyn Future<Output = Result<crate::api::NonStreamingResponse, ApiError>> + Send + '_>>
    {
        let web_search_options = match super::ensure_carried(
            &request.messages,
            "openai",
            super::CarriedMedia::ImagesAndDocuments,
        )
        .and_then(|()| encode_provider_tools(&options.provider_tools))
        {
            Ok(options) => options,
            Err(error) => return Box::pin(async move { Err(error) }),
        };
        let system = request.system.clone();
        let tools = request.tools.clone();
        let model = options
            .model
            .clone()
            .unwrap_or_else(|| crate::error::recover_guard(self.model.lock()).clone());
        let rf = options.response_format.as_ref();
        let body = self.with_completion_knobs(
            RequestBody::build(
                &model,
                &request.messages,
                system.as_deref(),
                tools.as_deref(),
                rf,
                &options.tool_constraint,
                self.replay_reasoning,
            )
            .with_reasoning_effort(options.effort.or(self.thinking_effort))
            .with_web_search_options(web_search_options),
        );
        let url = self.completions_url();

        Box::pin(async move {
            let (resp, mut exchange) = Self::post_completions(
                self.transport.as_ref(),
                &url,
                &self.api_key,
                &body.to_json(false),
                Some(&self.rate_limit),
                &self.wire_slot(),
            )
            .await?;
            let meta = crate::provider::forensics::capture_provider_meta(&resp.headers);
            let resp = match super::read_bounded_body(resp).await {
                Ok(resp) => resp,
                Err(error) => return Err(exchange.fail(error.with_provider_meta(meta.clone()))),
            };
            exchange.on_chunk("", &resp);
            let raw = serde_json::from_slice::<Value>(&resp).map_err(|e| {
                exchange.report_error(ApiError::http(e.to_string()).with_provider_meta(meta))
            })?;
            let response =
                Self::build_response(&raw).map_err(|error| exchange.report_error(error))?;
            exchange.end_ok();
            Ok(response)
        })
    }
}

/// Builder for [`OpenAiClient`].
///
/// Created via [`OpenAiClientBuilder::default`] or
/// [`OpenAiClient::builder`]. All fields have sensible defaults except
/// `api_key`, which must be set before [`build`](Self::build).
pub struct OpenAiClientBuilder {
    /// The API key for authentication (required).
    ///
    /// Must be set before building. Sent as the `Authorization: Bearer`
    /// header on every request.
    api_key: Option<String>,

    /// The base URL for API requests.
    ///
    /// Defaults to `https://api.openai.com/v1`. Override for
    /// `DeepSeek`, `Grok`, `Ollama`, `vLLM`, or other OpenAI-compatible endpoints.
    base_url: String,

    /// The default model identifier.
    ///
    /// Can be changed at runtime via [`OpenAiClient::set_model`].
    model: String,

    /// Shared HTTP client configuration (timeouts, pool, TCP).
    ///
    /// Holds the timeout, connection-pool, and TCP knobs that apply to the
    /// internally-built `reqwest::Client`, or an externally-supplied client
    /// injected via [`with_http_client`](Self::with_http_client).
    http: super::HttpClientConfig,

    /// The host's wire tap, set by [`with_wire_tap`](Self::with_wire_tap).
    ///
    /// Carried into the built client as given; the builder never reads
    /// it, and `None` is the default a client without a tap keeps.
    #[cfg(feature = "wire-tap")]
    wire_tap: Option<std::sync::Arc<dyn super::wire::WireTap>>,

    /// Whether to request `stream_options.include_usage` on streaming requests.
    ///
    /// Defaults to `true`. Disable for OpenAI-compatible servers that reject
    /// the parameter (older Ollama, some self-hosted deployments). Read by
    /// [`build`](Self::build) and stored on [`OpenAiClient`].
    stream_usage: bool,

    /// The client-level thinking-effort default.
    ///
    /// `None` (the default) sends every request without a reasoning
    /// parameter. When set, the level rides each request's
    /// `reasoning_effort` unless a per-request
    /// [`RequestOptions::effort`](crate::structured::RequestOptions::effort)
    /// names another. Read by [`build`](Self::build) and stored on
    /// [`OpenAiClient`].
    thinking_effort: Option<crate::structured::ThinkingEffort>,

    /// The completion budget forwarded as `max_tokens` on every request.
    ///
    /// `None` (the default) sends no `max_tokens` field — the provider's
    /// server default governs generation length. Read by
    /// [`build`](Self::build) and stored on [`OpenAiClient`].
    max_tokens: Option<u32>,

    /// The `presence_penalty` sampling knob forwarded on every request.
    ///
    /// `None` (the default) sends no `presence_penalty` field. Read by
    /// [`build`](Self::build) and stored on [`OpenAiClient`].
    presence_penalty: Option<f32>,

    /// The `frequency_penalty` sampling knob forwarded on every request.
    ///
    /// `None` (the default) sends no `frequency_penalty` field. Read by
    /// [`build`](Self::build) and stored on [`OpenAiClient`].
    frequency_penalty: Option<f32>,

    /// Whether prior-turn reasoning is replayed on outgoing requests.
    ///
    /// Set via [`OpenAiClientBuilder::replay_reasoning`]; see the
    /// client field's docs for the wire shape.
    replay_reasoning: bool,

    /// Error-reporting state for values seeded by the provider-profile
    /// builders.
    ///
    /// Carries the credential variable a seeded key came from and the
    /// error for a required seeded model that was absent; consulted by
    /// [`build`](Self::build).
    seed: super::ProfileSeed,
}

impl Default for OpenAiClientBuilder {
    fn default() -> Self {
        Self {
            api_key: None,
            base_url: DEFAULT_BASE_URL.into(),
            model: DEFAULT_MODEL.into(),
            http: super::HttpClientConfig::default(),
            #[cfg(feature = "wire-tap")]
            wire_tap: None,
            stream_usage: true,
            thinking_effort: None,
            max_tokens: None,
            presence_penalty: None,
            frequency_penalty: None,
            replay_reasoning: false,
            seed: super::ProfileSeed::default(),
        }
    }
}

impl OpenAiClientBuilder {
    /// Set the API key for authentication.
    ///
    /// Required — [`build`](Self::build) returns an error if this is not set.
    /// The key is sent as the `Authorization: Bearer <key>` header on every
    /// request. An explicit key supersedes a seeded one, including the
    /// missing-key error the seed would otherwise name.
    #[must_use]
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self.seed.key_env_name = None;
        self
    }

    /// Set the base URL for API requests.
    ///
    /// Defaults to `https://api.openai.com/v1`. Override when targeting an
    /// OpenAI-compatible endpoint (e.g. `https://api.deepseek.com/v1`,
    /// `http://localhost:11434/v1` for Ollama, or a vLLM server).
    /// Trailing `/` separators are trimmed, so joined request paths never
    /// contain `//` — a `…/v1/` base behaves identically to `…/v1`.
    #[must_use]
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into().trim_end_matches('/').to_string();
        self
    }

    /// Set the default model identifier.
    ///
    /// The model string is sent as the `model` field on every request,
    /// unless a per-request
    /// [`RequestOptions::model`](crate::structured::RequestOptions::model)
    /// override names another. Can also be swapped wholesale at runtime
    /// via [`OpenAiClient::set_model`]. An explicit model overrides any
    /// seeded value from the provider-profile builders, including a
    /// required seed whose environment variable was unset.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self.seed.missing_model_error = None;
        self
    }

    /// Set the completion budget sent as `max_tokens` on every request.
    ///
    /// `None` by default — the field is omitted entirely and the
    /// provider's server default governs generation length, the
    /// byte-identical legacy shape. When set, every streaming and
    /// non-streaming request carries the value, bounding worst-case
    /// output for hosts that need a tighter cap than the server's. A
    /// later call wins over an earlier one, matching the family's
    /// builder convention.
    #[must_use]
    pub fn with_max_tokens(mut self, tokens: u32) -> Self {
        self.max_tokens = Some(tokens);
        self
    }

    /// Set the `presence_penalty` sampling knob for every request.
    ///
    /// `None` by default — the field is omitted entirely. Positive
    /// values push the model toward new topics (the standard softening
    /// knob against repetition attractors); the accepted range is
    /// provider-defined (OpenAI documents `-2.0` to `2.0`) and is not
    /// clamped here — an out-of-range value surfaces the provider's
    /// own rejection. A NaN or infinite value fails
    /// [`build`](Self::build): it cannot serialize as a JSON number and
    /// would silently drop the knob from the wire. A later call wins
    /// over an earlier one.
    #[must_use]
    pub fn with_presence_penalty(mut self, penalty: f32) -> Self {
        self.presence_penalty = Some(penalty);
        self
    }

    /// Set the `frequency_penalty` sampling knob for every request.
    ///
    /// `None` by default — the field is omitted entirely. Positive
    /// values penalize tokens in proportion to how often they already
    /// appeared, scaling with repetition count; the accepted range is
    /// provider-defined (OpenAI documents `-2.0` to `2.0`) and is not
    /// clamped here — an out-of-range value surfaces the provider's own
    /// rejection. A NaN or infinite value fails
    /// [`build`](Self::build): it cannot serialize as a JSON number and
    /// would silently drop the knob from the wire. A later call wins
    /// over an earlier one.
    #[must_use]
    pub fn with_frequency_penalty(mut self, penalty: f32) -> Self {
        self.frequency_penalty = Some(penalty);
        self
    }

    /// Seed the API key from a resolved environment lookup.
    ///
    /// Provider-profile builders call this with the value of the
    /// provider's credential variable (or `None` when unset). An absent
    /// seed leaves the key unset — [`build`](Self::build) then fails
    /// naming `missing_env` — while an explicit
    /// [`with_api_key`](Self::with_api_key) overrides the seed.
    #[cfg(any(
        feature = "deepseek",
        feature = "grok",
        feature = "azure",
        feature = "moonshot"
    ))]
    #[must_use]
    pub(super) fn with_key_seed(mut self, key: Option<String>, missing_env: &'static str) -> Self {
        self.api_key = key;
        self.seed.seed_key(missing_env);
        self
    }

    /// Record a fatal seeded-fact problem to raise before the credential
    /// check.
    ///
    /// [`azure_builder`](crate::provider::azure_builder) calls this with
    /// its resource-name validation outcome; the carried [`ApiError`] is
    /// returned verbatim by [`build`](Self::build), ahead of the
    /// credential and model checks, preserving the constructor's error
    /// order.
    #[cfg(feature = "azure")]
    #[must_use]
    pub(super) fn with_seed_error(mut self, error: Option<ApiError>) -> Self {
        if let Some(error) = error {
            self.seed.reject_seed(error);
        }
        self
    }

    /// Seed a required model from a resolved environment lookup.
    ///
    /// [`azure_builder`](crate::provider::azure_builder) calls this with
    /// the deployment variable's value (or `None` when unset); the
    /// carried error is raised by [`build`](Self::build) when the seed
    /// is absent and [`with_model`](Self::with_model) does not supply
    /// one.
    #[cfg(feature = "azure")]
    #[must_use]
    pub(super) fn with_required_model_seed(
        mut self,
        model: Option<String>,
        missing_error: ApiError,
    ) -> Self {
        match model {
            Some(model) => self.model = model,
            None => self.seed.require_model(missing_error),
        }
        self
    }

    /// Set the HTTP read timeout.
    ///
    /// This bounds *idleness* — how long a gap between bytes on the
    /// connection may last — not the total request lifetime: a stream
    /// that keeps producing bytes runs as long as it keeps producing.
    /// Defaults to 120 seconds. Ignored when a client was supplied via
    /// [`with_http_client`](Self::with_http_client); bound the whole
    /// turn with a [`StreamHandler`](crate::stream::handler::StreamHandler)
    /// total timeout instead.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.http = self.http.with_timeout(timeout);
        self
    }

    /// Set the TCP connection establishment timeout.
    ///
    /// Defaults to 10 seconds. Ignored when a client was supplied via
    /// [`with_http_client`](Self::with_http_client).
    #[must_use]
    pub fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.http = self.http.with_connect_timeout(timeout);
        self
    }

    /// Inject a pre-built, shared `reqwest::Client`.
    ///
    /// When set, the client's connection pool is shared with every other
    /// provider built from the same handle, and the pool/TCP knobs are
    /// ignored. Configure timeouts on the injected client, not here.
    #[must_use]
    pub fn with_http_client(mut self, client: reqwest::Client) -> Self {
        self.http = self.http.with_http_client(client);
        self
    }

    /// Send every request through a transport of the host's choosing.
    ///
    /// The client builds the same request it always built — method, URL,
    /// headers with the credential marked sensitive, the serialized body
    /// — and hands it to `transport` instead of the reqwest carrier; a
    /// cassette replayer, a recording proxy, or a test double stands in
    /// for the network without a byte of the client changing. A builder
    /// that also named a client with
    /// [`with_http_client`](Self::with_http_client) sends through the
    /// transport; the pool and timeout knobs are ignored either way.
    /// # Example
    ///
    /// A double answering the model listing from memory, so the client
    /// never opens a connection:
    ///
    /// ```
    /// # async fn example() -> Result<(), loopctl::api::error::ApiError> {
    /// use loopctl::api::ApiClient;
    /// use loopctl::api::error::ApiError;
    /// use loopctl::provider::OpenAiClient;
    /// use loopctl::transport::{
    ///     BoxSendFuture, HttpTransport, TransportRequest, TransportResponse,
    /// };
    /// use std::sync::Arc;
    ///
    /// #[derive(Debug)]
    /// struct ListingDouble;
    ///
    /// impl HttpTransport for ListingDouble {
    ///     fn send(
    ///         &self,
    ///         _request: TransportRequest,
    ///     ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
    ///         let body = br#"{"data":[{"id":"gpt-test"}]}"#.to_vec();
    ///         Box::pin(async move {
    ///             Ok(TransportResponse::from_bytes(200, Vec::new(), body))
    ///         })
    ///     }
    ///
    ///     fn name(&self) -> &'static str {
    ///         "listing-double"
    ///     }
    /// }
    ///
    /// let client = OpenAiClient::builder()
    ///     .with_api_key("sk-test")
    ///     .with_transport(Arc::new(ListingDouble))
    ///     .build()?;
    /// let models = client.list_models().await?;
    /// assert_eq!(models[0].id, "gpt-test");
    /// # Ok::<(), ApiError>(())
    /// # }
    /// # fn main() {
    /// #     tokio::runtime::Runtime::new().unwrap().block_on(example()).unwrap();
    /// # }
    /// ```
    #[must_use]
    pub fn with_transport(mut self, transport: Arc<dyn HttpTransport>) -> Self {
        self.http = self.http.with_transport(transport);
        self
    }

    /// Install a tap on every exchange this client makes: each request's
    /// head and body bytes as sent, the response's head, every streamed
    /// frame as it arrived, and one summary at the end, with credential
    /// headers and key-like query values redacted by name.
    ///
    /// A client built without a tap sends and reads exactly as before. The
    /// request body is serialized in the client, so the bytes the tap
    /// reports are the bytes that leave.
    #[must_use]
    #[cfg(feature = "wire-tap")]
    pub fn with_wire_tap(mut self, tap: std::sync::Arc<dyn super::wire::WireTap>) -> Self {
        self.wire_tap = Some(tap);
        self
    }

    /// Control whether streaming requests include `stream_options.include_usage`.
    ///
    /// Defaults to `true` — real OpenAI, `DeepSeek`, and Grok support it and
    /// send a final usage chunk. Pass `false` for OpenAI-compatible servers
    /// that reject the parameter with a validation error (older Ollama, some
    /// self-hosted vLLM/LM Studio deployments). When disabled, streamed turns
    /// report `usage: None` instead of real token counts.
    ///
    /// Ignored on non-streaming requests.
    #[must_use]
    pub fn with_stream_usage(mut self, enabled: bool) -> Self {
        self.stream_usage = enabled;
        self
    }

    /// Set the client-level thinking-effort default.
    ///
    /// The level rides every request's `reasoning_effort` field (mapped
    /// per [`ThinkingEffort`](crate::structured::ThinkingEffort)'s table), unless the request carries its
    /// own [`RequestOptions::effort`](crate::structured::RequestOptions::effort)
    /// — the per-request value always wins, and an unset client default
    /// leaves unconfigured requests byte-identical to prior versions.
    #[must_use]
    pub fn thinking_effort(mut self, effort: crate::structured::ThinkingEffort) -> Self {
        self.thinking_effort = Some(effort);
        self
    }

    /// Replay prior-turn reasoning on outgoing requests.
    ///
    /// Off by default. When enabled, each history
    /// [`MessagePart::Thinking`] rides back joined, in part order, as
    /// the assistant message's `reasoning_content` field — the native
    /// round-trip lane of reasoning-capable OpenAI-compatible
    /// providers (the client field's docs state per-provider support).
    #[must_use]
    pub fn replay_reasoning(mut self, enabled: bool) -> Self {
        self.replay_reasoning = enabled;
        self
    }

    /// Set the maximum idle connections kept alive per host.
    ///
    /// Defaults to reqwest's built-in default (unlimited). Ignored when a
    /// client was supplied via [`with_http_client`](Self::with_http_client).
    #[must_use]
    pub fn with_pool_max_idle_per_host(mut self, n: usize) -> Self {
        self.http = self.http.with_pool_max_idle_per_host(n);
        self
    }

    /// Set how long an idle connection stays in the pool before being closed.
    ///
    /// Defaults to reqwest's built-in default (90s). Ignored when a client
    /// was supplied via [`with_http_client`](Self::with_http_client).
    #[must_use]
    pub fn with_pool_idle_timeout(mut self, d: Duration) -> Self {
        self.http = self.http.with_pool_idle_timeout(d);
        self
    }

    /// Set the OS-level TCP keepalive interval.
    ///
    /// Defaults to disabled (reqwest default). Ignored when a client was
    /// supplied via [`with_http_client`](Self::with_http_client).
    #[must_use]
    pub fn with_tcp_keepalive(mut self, d: Duration) -> Self {
        self.http = self.http.with_tcp_keepalive(d);
        self
    }

    /// Control whether `TCP_NODELAY` is set on connections.
    ///
    /// Defaults to `true` — SSE streaming benefits from disabling Nagle's
    /// algorithm. Pass `false` to re-enable it. Ignored when a client was
    /// supplied via [`with_http_client`](Self::with_http_client).
    #[must_use]
    pub fn with_tcp_nodelay(mut self, enabled: bool) -> Self {
        self.http = self.http.with_tcp_nodelay(enabled);
        self
    }

    /// Build the client.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if a seeded fact is invalid or missing — an
    /// invalid Azure resource name first, then the credential (naming the
    /// provider's variable when the key came seeded from a
    /// provider-profile builder), then a required seeded model (Azure's
    /// deployment name) — or if no API key was set at all.
    pub fn build(self) -> Result<OpenAiClient, ApiError> {
        if let Some(error) = self.seed.seed_error {
            return Err(error);
        }
        for (name, value) in [
            ("presence_penalty", self.presence_penalty),
            ("frequency_penalty", self.frequency_penalty),
        ] {
            if value.is_some_and(|penalty| !penalty.is_finite()) {
                return Err(ApiError::config_validation(format!(
                    "{name} must be a finite number — a NaN or infinite value cannot ride \
                     the wire as a JSON number and would serialize as null, silently \
                     dropping the knob"
                )));
            }
        }
        let api_key = self.api_key.ok_or_else(|| match self.seed.key_env_name {
            Some(name) => ApiError::auth_invalid_key(format!("{name} not set")),
            None => ApiError::auth_invalid_key("API key not provided"),
        })?;
        if let Some(error) = self.seed.missing_model_error {
            return Err(error);
        }
        let transport = self.http.build_transport()?;

        Ok(OpenAiClient {
            transport,
            api_key,
            base_url: self.base_url,
            model: std::sync::Mutex::new(self.model),
            stream_usage: self.stream_usage,
            thinking_effort: self.thinking_effort,
            max_tokens: self.max_tokens,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            replay_reasoning: self.replay_reasoning,
            context_window_probe: std::sync::Mutex::new(ProbeCache::Unprobed),
            rate_limit: super::RateLimitSlot::default(),
            #[cfg(feature = "wire-tap")]
            wire_tap: self.wire_tap,
        })
    }
}

/// A built OpenAI Chat Completions request body.
///
/// Separating construction from serialization lets us reuse the same
/// body for both streaming and non-streaming requests, toggling only
/// the `stream` flag via [`to_json`](Self::to_json).
struct RequestBody {
    /// The model identifier sent as the `model` field on every request.
    ///
    /// Copied from [`OpenAiClient`]'s model field (which is mutable at
    /// runtime via [`ApiClient::set_model`]). Each request carries it so
    /// the provider knows which model to invoke.
    model: String,

    /// The conversation messages converted to OpenAI's JSON format.
    ///
    /// Each message is an object with `role` (`"system"`, `"user"`, or
    /// `"assistant"`) and `content` (text string, tool-call array, or tool
    /// result). Built by [`RequestBody::build`] from the framework's
    /// [`Message`] list via [`convert_message`].
    messages: Vec<Value>,

    /// The registered tools in OpenAI function-calling format.
    ///
    /// `None` when no tools are registered or when `response_format`
    /// is set — the two are mutually exclusive on the wire.
    tools: Option<Vec<Value>>,

    /// The structured-output `response_format` JSON object.
    ///
    /// `None` when structured output is not requested; when `Some`, the
    /// field is emitted as `response_format: { type: "json_schema", ... }`
    /// and `tools` is suppressed.
    response_format: Option<Value>,

    /// Grammar to pass through as `guided_json` for vLLM-style
    /// grammar-aware samplers.
    ///
    /// `None` unless the caller set
    /// [`ToolConstraint::Grammar`](crate::structured::ToolConstraint::Grammar)
    /// and no `response_format` was set. Stored as a string so the body
    /// is serializable without re-borrowing the trait object.
    guided_json: Option<String>,

    /// The top-level `reasoning_effort` for reasoning-capable models.
    ///
    /// `None` omits the parameter entirely — the byte-identical
    /// default. Carries the level's own wire label verbatim per
    /// [`ThinkingEffort`](crate::structured::ThinkingEffort)'s
    /// table — `Max` rides as `"max"`, never clamped to a lower
    /// step.
    reasoning_effort: Option<&'static str>,

    /// The `max_tokens` completion budget.
    ///
    /// `None` omits the field entirely — the server default governs
    /// generation length, the byte-identical legacy shape. Set from the
    /// client's knob via [`with_max_tokens`](Self::with_max_tokens).
    max_tokens: Option<u32>,

    /// The `presence_penalty` sampling value.
    ///
    /// `None` omits the field entirely. Set from the client's knob via
    /// [`with_presence_penalty`](Self::with_presence_penalty).
    presence_penalty: Option<f32>,

    /// The `frequency_penalty` sampling value.
    ///
    /// `None` omits the field entirely. Set from the client's knob via
    /// [`with_frequency_penalty`](Self::with_frequency_penalty).
    frequency_penalty: Option<f32>,

    /// Whether to request `stream_options.include_usage` when streaming.
    ///
    /// Defaults to `true` (real OpenAI supports it). Disabled for providers
    /// that reject the parameter (older Ollama, some self-hosted servers)
    /// via [`with_stream_usage`](Self::with_stream_usage). Ignored on
    /// non-streaming requests.
    stream_usage: bool,

    /// The `web_search_options` object for a provider-native web search.
    ///
    /// `None` — the default — omits the field. `Some` carries the one
    /// provider tool this wire spells, a `web_search` definition, as the
    /// object the Chat Completions API reads: the definition's `config`
    /// when it is an object, an empty object otherwise. Set from the
    /// request's options via
    /// [`with_web_search_options`](Self::with_web_search_options).
    web_search_options: Option<Value>,
}

impl RequestBody {
    /// Translate the framework's [`Message`] list into the OpenAI Chat
    /// Completions request shape.
    ///
    /// Converts messages to OpenAI's `role`/`content` JSON format, wraps
    /// tool schemas in the `function` envelope, and applies the
    /// tool-call constraint:
    /// - When `response_format` is set, suppresses `tools` (OpenAI's
    ///   structured output and free-form tool-calling are mutually
    ///   exclusive) and emits the `response_format: json_schema` object.
    ///   Any `tool_constraint` is ignored in this case.
    /// - Otherwise, when `tool_constraint` is `Strict`, wraps each tool
    ///   via [`convert_tools_strict`] (tightens the schema and sets
    ///   `strict: true`).
    /// - When `tool_constraint` is `Grammar(g)`, captures the grammar
    ///   string for `guided_json` emission in [`to_json`](Self::to_json).
    fn build(
        model: &str,
        messages: &[Message],
        system: Option<&str>,
        tools: Option<&[ToolSchema]>,
        response_format: Option<&crate::structured::ResponseFormat>,
        tool_constraint: &ToolConstraint,
        replay_reasoning: bool,
    ) -> Self {
        let tools = tools.filter(|t| !t.is_empty());
        let mut msgs = Vec::with_capacity(messages.len().saturating_add(1));

        if let Some(sys) = system {
            msgs.push(serde_json::json!({ "role": "system", "content": sys }));
        }

        for m in messages {
            msgs.extend(convert_message(m, replay_reasoning));
        }

        let (tools, guided_json) = if response_format.is_some() {
            (None, None)
        } else {
            match tool_constraint {
                ToolConstraint::None => (tools.map(convert_tools), None),
                ToolConstraint::Strict => (tools.map(convert_tools_strict), None),
                #[cfg(feature = "grammar")]
                ToolConstraint::Grammar(provider) => {
                    let has_tools = tools.is_some_and(|t| !t.is_empty());
                    let guided_json = has_tools.then(|| {
                        let grammar = provider.grammar().to_string();
                        tracing::debug!(
                            envelope = "whole-output guided_json",
                            grammar_bytes = grammar.len(),
                            "the constrained request rides the whole-output grammar envelope"
                        );
                        grammar
                    });
                    (tools.map(convert_tools), guided_json)
                }
            }
        };

        let rf = response_format.map(|rf| {
            serde_json::json!({
                "type": "json_schema",
                "json_schema": {
                    "name": rf.name,
                    "schema": rf.schema,
                    "strict": rf.strict
                }
            })
        });

        Self {
            model: model.into(),
            messages: msgs,
            tools,
            response_format: rf,
            guided_json,
            stream_usage: true,
            reasoning_effort: None,
            max_tokens: None,
            presence_penalty: None,
            frequency_penalty: None,
            web_search_options: None,
        }
    }

    /// Set the `reasoning_effort` label for a thinking-effort level.
    ///
    /// The level is mapped by [`reasoning_effort_label`] and emitted by
    /// [`to_json`](Self::to_json) whenever it is set, on both the
    /// streaming and non-streaming bodies. The client-level default and
    /// any per-request
    /// [`effort`](crate::structured::RequestOptions::effort) reach this
    /// seam already resolved — the request's value wins over the
    /// client's.
    #[must_use]
    fn with_reasoning_effort(mut self, effort: Option<crate::structured::ThinkingEffort>) -> Self {
        self.reasoning_effort = effort.map(reasoning_effort_label);
        self
    }

    /// Control whether the streaming body sets `stream_options.include_usage`.
    ///
    /// The flag is read by [`to_json`](Self::to_json) and ignored on
    /// non-streaming requests — a body built for `create_message` never
    /// carries `stream_options`.
    fn with_stream_usage(mut self, enabled: bool) -> Self {
        self.stream_usage = enabled;
        self
    }

    /// Attach the `max_tokens` completion budget.
    ///
    /// `None` (the [`RequestBody::build`] default) omits the field from
    /// [`to_json`](Self::to_json) output entirely; `Some` emits the
    /// value as a JSON number on both the streaming and non-streaming
    /// bodies.
    #[must_use]
    fn with_max_tokens(mut self, tokens: Option<u32>) -> Self {
        self.max_tokens = tokens;
        self
    }

    /// Attach the `presence_penalty` sampling value.
    ///
    /// `None` omits the field; `Some` emits the value as a JSON number
    /// on both the streaming and non-streaming bodies.
    #[must_use]
    fn with_presence_penalty(mut self, penalty: Option<f32>) -> Self {
        self.presence_penalty = penalty;
        self
    }

    /// Attach the `frequency_penalty` sampling value.
    ///
    /// `None` omits the field; `Some` emits the value as a JSON number
    /// on both the streaming and non-streaming bodies.
    #[must_use]
    fn with_frequency_penalty(mut self, penalty: Option<f32>) -> Self {
        self.frequency_penalty = penalty;
        self
    }

    /// Attach the `web_search_options` object a provider tool spelled.
    ///
    /// `None` omits the field; `Some` emits the object as the Chat
    /// Completions API reads it — the shape
    /// [`encode_provider_tools`] gives for a `web_search` definition — on
    /// both the streaming and non-streaming bodies. Set by the
    /// `*_with_options` entry points from the request's
    /// [`provider_tools`](crate::structured::RequestOptions::provider_tools).
    fn with_web_search_options(mut self, options: Option<Value>) -> Self {
        self.web_search_options = options;
        self
    }

    /// Serialize to a [`serde_json::Value`] for the HTTP request body.
    ///
    /// Emits `model`, `messages`, `stream` (toggled by the parameter),
    /// and `tools`. When streaming and [`stream_usage`](Self::stream_usage)
    /// is enabled, sets `stream_options.include_usage` so the server appends a
    /// final usage chunk. When `response_format` is set, appends the
    /// `response_format` key; otherwise omits it entirely (not `null`). When a
    /// grammar was captured, appends `guided_json`. When a thinking-effort
    /// level was resolved in, appends `reasoning_effort`; otherwise omits
    /// it entirely. When [`web_search_options`](Self::web_search_options)
    /// is set, appends it; otherwise omits it.
    fn to_json(&self, stream: bool) -> Value {
        let mut body = serde_json::json!({
            "model": self.model,
            "messages": self.messages,
            "stream": stream,
        });
        if let Some(obj) = body.as_object_mut() {
            if stream && self.stream_usage {
                obj.insert(
                    "stream_options".to_string(),
                    serde_json::json!({"include_usage": true}),
                );
            }
            if let Some(tools) = &self.tools {
                obj.insert("tools".to_string(), Value::Array(tools.clone()));
            }
            if let Some(rf) = &self.response_format {
                obj.insert("response_format".to_string(), rf.clone());
            }
            if let Some(grammar) = &self.guided_json {
                obj.insert("guided_json".to_string(), Value::String(grammar.clone()));
            }
            if let Some(effort) = self.reasoning_effort {
                obj.insert(
                    "reasoning_effort".to_string(),
                    Value::String(effort.to_owned()),
                );
            }
            if let Some(max_tokens) = self.max_tokens {
                obj.insert("max_tokens".to_string(), Value::from(max_tokens));
            }
            if let Some(presence) = self.presence_penalty {
                obj.insert(
                    "presence_penalty".to_string(),
                    Value::from(f64::from(presence)),
                );
            }
            if let Some(frequency) = self.frequency_penalty {
                obj.insert(
                    "frequency_penalty".to_string(),
                    Value::from(f64::from(frequency)),
                );
            }
            if let Some(options) = &self.web_search_options {
                obj.insert("web_search_options".to_string(), options.clone());
            }
        }
        body
    }
}

/// The Chat Completions `reasoning_effort` label for one effort level.
///
/// The level's own name, verbatim, from
/// [`ThinkingEffort`](crate::structured::ThinkingEffort)'s table:
/// `None` sends `"none"`, `Minimal` `"minimal"`, `Xhigh` `"xhigh"`,
/// and `Max` `"max"` — the ladder does not clamp. A provider whose
/// parameter tops out lower (stock OpenAI accepts neither `"xhigh"`
/// nor `"max"`) rejects the label with its own error, which surfaces
/// the mismatch instead of silently downgrading the run.
fn reasoning_effort_label(effort: crate::structured::ThinkingEffort) -> &'static str {
    match effort {
        crate::structured::ThinkingEffort::None => "none",
        crate::structured::ThinkingEffort::Minimal => "minimal",
        crate::structured::ThinkingEffort::Low => "low",
        crate::structured::ThinkingEffort::Medium => "medium",
        crate::structured::ThinkingEffort::High => "high",
        crate::structured::ThinkingEffort::Xhigh => "xhigh",
        crate::structured::ThinkingEffort::Max => "max",
    }
}

/// Convert a single framework [`Message`] into the OpenAI JSON shape.
///
/// OpenAI expects assistant messages with `tool_calls` to carry them in
/// a dedicated array, tool results to use the `tool` role, and plain
/// text to use a simple `{role, content}` pair. A single loopctl message
/// with multiple tool-result parts expands to one OpenAI `tool` message per
/// result, so the return is a vector; text parts alongside tool results are
/// preserved as a trailing `user` message after the `tool` messages. A tool
/// result's `is_error` flag is not forwarded — the Chat Completions `tool`
/// message has no error field; the output text itself conveys failures
/// (Anthropic's wire format is the one that carries an explicit flag).
/// Thinking parts ride only when `replay_reasoning` is set, joined in
/// part order into the assistant's `reasoning_content`; an image part rides
/// in a user message as an `image_url` data URL and a document as a `file`
/// part whose `file_data` is a data URL under its media type, each in part
/// order beside the text ([`user_content`]) — one anywhere else is refused
/// before the body is built.
fn convert_message(m: &Message, replay_reasoning: bool) -> Vec<Value> {
    let role = match m.role {
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::System => "system",
    };
    let mut text_parts: Vec<&str> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut tool_results: Vec<Value> = Vec::new();
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut has_media = false;

    for p in &m.parts {
        match p {
            MessagePart::Text { text } => text_parts.push(text.as_str()),
            MessagePart::Thinking { text, .. } if replay_reasoning && !text.is_empty() => {
                super::record_reasoning_block("as_text");
                reasoning_parts.push(super::replay_reasoning_tail(text));
            }
            MessagePart::ToolCall {
                id, name, input, ..
            } => {
                tool_calls.push(serde_json::json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": input_to_string(input),
                    }
                }));
            }
            MessagePart::ToolResult {
                call_id, output, ..
            } => {
                tool_results.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": output.to_string(),
                }));
            }
            MessagePart::Thinking { .. } => {
                super::record_reasoning_block("skipped");
                super::record_reasoning_skip();
            }
            MessagePart::ProviderEvent { .. } => {}
            MessagePart::Image { .. } | MessagePart::Document { .. } => has_media = true,
        }
    }

    let reasoning = (!reasoning_parts.is_empty()).then(|| reasoning_parts.join("\n"));

    if !tool_calls.is_empty() {
        let mut message = build_assistant_message(role, &tool_calls, &text_parts);
        if let (Some(reasoning), Some(obj)) = (reasoning.as_deref(), message.as_object_mut()) {
            obj.insert(
                "reasoning_content".to_string(),
                Value::String(reasoning.to_string()),
            );
        }
        vec![message]
    } else if !tool_results.is_empty() {
        if !text_parts.is_empty() || has_media {
            tool_results.push(serde_json::json!({
                "role": "user",
                "content": user_content(m, &text_parts.join(""), has_media),
            }));
        }
        if let Some(reasoning) = reasoning.as_deref() {
            tool_results.push(serde_json::json!({
                "role": "user",
                "content": format!("[prior assistant reasoning]\n{reasoning}"),
            }));
        }
        tool_results
    } else {
        let mut message = serde_json::json!({
            "role": role,
            "content": user_content(m, &text_parts.join(""), has_media),
        });
        if let (Some(reasoning), Some(obj)) = (reasoning.as_deref(), message.as_object_mut()) {
            obj.insert(
                "reasoning_content".to_string(),
                Value::String(reasoning.to_string()),
            );
        }
        vec![message]
    }
}

/// The `content` of a user message: the joined text, or — when an image or
/// a document rides along — the text, image, and file parts in part order.
///
/// Chat Completions carries an image as an `image_url` whose URL is a data
/// URL of the base64 bytes under their media type, and a PDF document as a
/// `file` part whose `file_data` is the same kind of data URL under
/// `application/pdf`, with a `filename` beside it — the wire requires one,
/// so an untitled document is named `document.pdf`; a host that wants its
/// own name titles the part. A message with either switches from the plain
/// string to the parts array; every message without keeps the string it
/// always serialized to.
fn user_content(m: &Message, text: &str, has_media: bool) -> Value {
    if !has_media {
        return Value::String(text.to_string());
    }
    let parts: Vec<Value> = m
        .parts
        .iter()
        .filter_map(|part| match part {
            MessagePart::Text { text } => Some(serde_json::json!({ "type": "text", "text": text })),
            MessagePart::Image { source } => Some(serde_json::json!({
                "type": "image_url",
                "image_url": { "url": format!("data:{};{},{}", source.media_type, source.encoding, source.data) },
            })),
            MessagePart::Document {
                source,
                media_type,
                title,
            } => Some(serde_json::json!({
                "type": "file",
                "file": {
                    "filename": title.clone().unwrap_or_else(|| "document.pdf".to_string()),
                    "file_data": format!("data:{};base64,{}", media_type.as_mime(), source.data),
                },
            })),
            _ => None,
        })
        .collect();
    Value::Array(parts)
}

/// Build an assistant message JSON object that includes `tool_calls`.
///
/// Constructs the OpenAI-shaped `{ role, content, tool_calls }` object from
/// the accumulated text parts and tool-call entries. When there is no text
/// (pure tool-call turn), `content` is set to `null` — OpenAI's convention
/// for tool-call-only assistant messages. The `tool_calls` array carries the
/// converted tool-call entries produced by [`convert_message`].
fn build_assistant_message(role: &str, tool_calls: &[Value], text_parts: &[&str]) -> Value {
    let text = text_parts.join("");
    let content = if text.is_empty() {
        Value::Null
    } else {
        Value::String(text)
    };
    serde_json::json!({
        "role": role,
        "content": content,
        "tool_calls": tool_calls,
    })
}

/// One annotation on an OpenAI message or delta as a provider event.
///
/// The annotation rides verbatim — a `url_citation` carries its `url`,
/// `title`, `start_index` and `end_index` — under its own `type` as the
/// kind, whatever that type is: the wire names its citations, and the
/// crate translates none of them.
fn provider_event_annotation(annotation: &Value) -> MessagePart {
    let kind = annotation
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("annotation");
    MessagePart::provider_event("openai", kind, annotation.clone())
}

/// Spell provider-native tools as the Chat Completions `web_search_options`.
///
/// This wire spells one provider tool: a `web_search` definition becomes
/// `web_search_options`, the definition's object `config` when it gave one
/// — `search_context_size`, `user_location` — and an empty object when the
/// config is null. A `name` has no carrier here and is dropped. Any other
/// kind is refused by name, as is a second `web_search` definition — the
/// field names one search — and a config that is not an object. No
/// definitions answer `None`, which omits the field.
///
/// # Errors
///
/// [`ApiError::config_validation`] naming the kind, for any kind but
/// `web_search`, for a second `web_search`, or for a non-object config.
fn encode_provider_tools(tools: &[ProviderToolDefinition]) -> Result<Option<Value>, ApiError> {
    let mut spelled = None;
    for tool in tools {
        if tool.kind != "web_search" {
            return Err(ApiError::config_validation(format!(
                "the OpenAI chat wire forwards `web_search` provider tools only; `{}` is not carried",
                tool.kind
            )));
        }
        if spelled.is_some() {
            return Err(ApiError::config_validation(
                "provider tools name `web_search` twice; the OpenAI chat wire carries one `web_search_options`",
            ));
        }
        let config = if tool.config.is_null() {
            serde_json::json!({})
        } else if tool.config.is_object() {
            tool.config.clone()
        } else {
            return Err(ApiError::config_validation(format!(
                "provider tool `{}` carries a config that is not an object; the OpenAI chat wire sends a config as the `web_search_options` object",
                tool.kind
            )));
        };
        spelled = Some(config);
    }
    Ok(spelled)
}

/// Convert framework tool schemas into the OpenAI `tools` array shape.
///
/// Each [`ToolSchema`] becomes a JSON object with `type: "function"` and a
/// nested `function` object carrying `name`, `description`, and `parameters`
/// (the framework's `input_schema`). When structured output is active
/// (`response_format` set), this function is not called — `tools` is
/// suppressed entirely.
fn convert_tools(tools: &[ToolSchema]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": t.tool,
                    "description": &t.description,
                    "parameters": t.input_schema.clone(),
                }
            })
        })
        .collect()
}

/// Convert framework tool schemas into the OpenAI `tools` array shape with
/// strict mode enabled.
///
/// Like [`convert_tools`], but tightens each tool's `parameters`
/// (recursive `additionalProperties: false` and full `required`) and sets
/// `strict: true` on each `function` entry. This is the
/// [`ToolConstraint::Strict`] path: OpenAI rejects a strict tool whose
/// schema isn't already tightened, so the tightening is done here rather
/// than left to the tool author.
fn convert_tools_strict(tools: &[ToolSchema]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            let parameters = tighten_json_schema(&t.input_schema);
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": t.tool,
                    "description": &t.description,
                    "parameters": parameters,
                    "strict": true,
                }
            })
        })
        .collect()
}

/// Serialize a JSON value to a compact string for the OpenAI `arguments` field.
///
/// OpenAI expects `arguments` to be a string containing JSON, so a raw
/// [`Value`] must be stringified. If the value is already a string we
/// pass it through unchanged.
fn input_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

use super::sse::SseReader;

impl SseReader {
    /// Extract the next SSE `data:` payload, blocking until one is
    /// available or the stream ends.
    ///
    /// Returns `Ok(None)` at end-of-stream (including `[DONE]`).
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if the underlying HTTP stream fails, or if
    /// a completed line is not valid UTF-8 (malformed provider data).
    async fn next_openai_data(&mut self) -> Result<Option<String>, ApiError> {
        loop {
            while let Some(line) = self.take_line()? {
                let Some(data) = super::sse_data_payload(&line) else {
                    continue;
                };
                if data == SSE_DONE {
                    self.mark_done_marker_seen();
                    return Ok(None);
                }
                return Ok(Some(data.into()));
            }
            if self.next_chunk().await?.is_none() {
                return Ok(None);
            }
        }
    }
}

/// A single SSE chunk from the OpenAI streaming API.
///
/// Each `data:` line in a streamed Chat Completions response deserializes
/// into one of these. The chunk carries the message identity, the model
/// that produced it, a list of [`OpenAiChoice`] deltas that the
/// [`StreamEmitter`] assembles into [`StreamEvent`]s, and — on the final
/// chunk when `stream_options.include_usage` is set — the cumulative
/// [`OpenAiUsage`] for the entire request.
#[derive(Deserialize)]
struct OpenAiChunk {
    /// Server-assigned identifier for the overall completion.
    ///
    /// Stable across every chunk in a single streamed response (for
    /// example `chatcmpl-abc123`); emitted once as the message id in
    /// the initial [`MessageStart`].
    id: String,

    /// Name of the model that produced this chunk.
    ///
    /// Echoed back by the server on the first chunk; forwarded in the
    /// initial [`MessageStart`] so downstream consumers know which model
    /// answered, even after a fallback switch.
    model: String,

    /// One entry per alternative the model is generating.
    ///
    /// In practice OpenAI streams a single choice (`n=1`), so this
    /// vector usually holds exactly one [`OpenAiChoice`] carrying the
    /// incremental [`OpenAiDelta`] for this chunk. When
    /// `stream_options.include_usage` is set, the final chunk carries an
    /// empty `choices` array and the cumulative [`OpenAiUsage`] in
    /// [`usage`](Self::usage).
    choices: Vec<OpenAiChoice>,

    /// Cumulative token usage, present only on the final chunk.
    ///
    /// Populated when the request sets `stream_options.include_usage`;
    /// `None` on every preceding chunk and on all chunks when the option
    /// is not set. The [`StreamEmitter`] stores this and includes it in
    /// the [`MessageDelta`](StreamEvent::MessageDelta) event.
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

impl OpenAiChunk {
    /// Parse a raw SSE data payload into an [`OpenAiChunk`].
    ///
    /// Returns `None` for malformed payloads so the caller can skip
    /// them without interrupting the stream. Payloads carrying a
    /// top-level `error` object are malformed as chunks by
    /// construction (they carry no `id`/`model`/`choices`); the caller
    /// re-parses those with [`OpenAiStreamError::parse`] instead of
    /// skipping them.
    fn parse(data: &str) -> Option<Self> {
        match serde_json::from_str(data) {
            Ok(chunk) => Some(chunk),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    data_len = data.len(),
                    "failed to parse OpenAI SSE chunk, skipping"
                );
                None
            }
        }
    }
}

/// The `data: {"error": {…}}` payload OpenAI-compatible endpoints emit
/// when a request fails after the stream has started.
///
/// OpenAI's own API reports mid-stream failures this way, and
/// OpenAI-compatible servers (vLLM, Ollama, gateways) widely mirror the
/// shape. The payload has no `id`/`model`/`choices`, so it never parses
/// as an [`OpenAiChunk`]; the stream loop parses it separately and
/// surfaces it as the stream's terminal error instead of skipping it —
/// otherwise a truncated response masquerades as a clean turn.
#[derive(Deserialize)]
struct OpenAiStreamError {
    /// Human-readable failure description from the provider.
    ///
    /// Forwarded verbatim into the classified error's message so the
    /// terminal failure names what the server actually said.
    message: String,

    /// Provider error class, e.g. `"rate_limit_error"` or `"server_error"`.
    ///
    /// `None` when a compatible server omits it; `rate_limit_error`
    /// routes the failure into [`ApiError::RateLimit`].
    #[serde(rename = "type", default)]
    kind: Option<String>,

    /// Machine-readable error code, when the server sends one.
    ///
    /// OpenAI uses string codes (`"rate_limit_exceeded"`); some
    /// compatible servers use numeric HTTP statuses. Either spelling of
    /// 429 marks a rate-limited request.
    #[serde(default)]
    code: Option<serde_json::Value>,
}

impl OpenAiStreamError {
    /// Parse a raw SSE data payload as a mid-stream error.
    ///
    /// Returns `Some` iff the payload is a JSON object carrying a
    /// top-level `error` — an object (the common shape; siblings such as
    /// a gateway-added `object` field are ignored) or a bare string
    /// (`data: {"error": "internal server error"}`, the shape several
    /// compatible servers emit). The stream loop calls this only after
    /// [`OpenAiChunk::parse`] has rejected the payload, so anything
    /// without an `error` key stays a skip.
    fn parse(data: &str) -> Option<Self> {
        let value: serde_json::Value = serde_json::from_str(data).ok()?;
        match value.get("error")? {
            serde_json::Value::String(message) => Some(Self {
                message: message.clone(),
                kind: None,
                code: None,
            }),
            serde_json::Value::Object(fields) => {
                serde_json::from_value(serde_json::Value::Object(fields.clone()))
                    .map_err(|e| {
                        tracing::warn!(
                            error = %e,
                            "failed to parse OpenAI mid-stream error payload"
                        );
                        e
                    })
                    .ok()
            }
            _ => None,
        }
    }

    /// Classify the error for the retry machinery.
    ///
    /// Mirrors the status-based classification of non-streaming
    /// responses: a rate-limited request becomes
    /// [`ApiError::RateLimit`] so the stream handler's rate-limit
    /// ladder — not the generic transport ladder — owns the response.
    /// Everything else stays a provider error message.
    fn classify(&self) -> ApiError {
        let numeric_status = self.code.as_ref().and_then(serde_json::Value::as_u64);
        let rate_limited = self.kind.as_deref() == Some("rate_limit_error")
            || numeric_status.is_some_and(|status| matches!(status, 429 | 503 | 529))
            || self.code.as_ref() == Some(&serde_json::json!("rate_limit_exceeded"));
        let mut detail = String::new();
        if let Some(kind) = &self.kind {
            detail.push_str(kind);
            detail.push_str(": ");
        }
        detail.push_str(&self.message);
        if let Some(status) = numeric_status {
            detail.push_str(" (HTTP ");
            detail.push_str(&status.to_string());
            detail.push(')');
        }
        if rate_limited {
            ApiError::RateLimit {
                retry_after: None,
                message: detail,
                meta: None,
            }
        } else {
            ApiError::api(detail)
        }
    }
}

/// A single alternative within an [`OpenAiChunk`].
///
/// Carries the incremental content for this turn (in `delta`) and, on
/// the final chunk for the choice, the reason the model stopped (in
/// `finish_reason`).
#[derive(Deserialize)]
struct OpenAiChoice {
    /// Incremental content for this chunk.
    ///
    /// `None` on the terminal chunk, which carries only a
    /// `finish_reason`.
    delta: Option<OpenAiDelta>,

    /// Why the model stopped generating, present only on the last chunk.
    ///
    /// Common values are `"stop"`, `"tool_calls"`, and `"length"`; the
    /// [`StreamEmitter`] maps it to a [`StreamEvent`] stop reason.
    finish_reason: Option<String>,
}

/// Token usage object carried by OpenAI's final streaming chunk.
///
/// Mirrors the `usage` field that appears on the last chunk when the request
/// sets `stream_options.include_usage`. Deserialized into a [`Usage`] so the
/// emitter can include it in the terminal [`MessageDelta`](StreamEvent::MessageDelta).
/// Both fields default to zero via `#[serde(default)]` so a partial usage
/// object from a non-conforming provider (e.g. one that omits
/// `completion_tokens`) does not fail deserialization and silently drop the
/// entire chunk.
#[derive(Deserialize)]
struct OpenAiUsage {
    /// Number of tokens in the input prompt.
    ///
    /// The provider names it `prompt_tokens`; defaults to 0 when the
    /// usage object omits it (see the struct docs on non-conforming
    /// providers).
    #[serde(default)]
    prompt_tokens: u64,

    /// Number of tokens in the output completion.
    ///
    /// The provider names it `completion_tokens`; defaults to 0 when
    /// omitted, and `From<&OpenAiUsage>` saturates it into the
    /// engine's `u32` counter.
    #[serde(default)]
    completion_tokens: u64,

    /// Breakdown of the input prompt's token counts.
    ///
    /// Present only on providers that report it; `None` leaves the
    /// cached share at zero.
    #[serde(default)]
    prompt_tokens_details: Option<OpenAiPromptTokensDetails>,

    /// Breakdown of the output completion's token counts.
    ///
    /// Present only on thinking models that report their reasoning
    /// spend; `None` leaves the reasoning share at zero — unreported,
    /// not zero-known.
    #[serde(default)]
    completion_tokens_details: Option<OpenAiCompletionTokensDetails>,
}

/// The `prompt_tokens_details` object inside an OpenAI usage report.
///
/// Carries the per-part breakdown of the prompt token count. Only
/// `cached_tokens` is read — the share of the prompt served from the
/// provider's automatic prompt cache — because that is the only member
/// the engine's [`Usage`] accounts for. Both the object and the field
/// default when absent, so servers that omit the breakdown (or report
/// it under a different shape) deserialize with a zero cached share
/// instead of failing the whole usage object.
#[derive(Deserialize, Default)]
struct OpenAiPromptTokensDetails {
    /// Number of prompt tokens served from the provider's prompt cache.
    ///
    /// Defaults to 0 when the details object omits it, and parses
    /// leniently — a non-numeric value (some OpenAI-compatible
    /// servers send one) reads as 0 rather than failing the
    /// enclosing usage object, so the prompt and completion counts
    /// survive.
    #[serde(default, deserialize_with = "count_or_zero")]
    cached_tokens: u64,
}

/// The `completion_tokens_details` object inside an OpenAI usage report.
///
/// Carries the per-part breakdown of the completion token count. Only
/// `reasoning_tokens` is read — the share of the completion a thinking
/// model spent reasoning, a subset of `completion_tokens`. The object
/// and the field both default when absent, so a non-thinking model's
/// report (which carries no breakdown) deserializes with a zero
/// reasoning share instead of failing the whole usage object.
#[derive(Deserialize, Default)]
struct OpenAiCompletionTokensDetails {
    /// Number of completion tokens spent reasoning.
    ///
    /// Defaults to 0 when the details object omits it, and parses
    /// leniently for the same reason as
    /// [`cached_tokens`](OpenAiPromptTokensDetails::cached_tokens): an
    /// unparseable placeholder from an OpenAI-compatible server reads
    /// as 0 rather than dropping the counts it rides in with.
    #[serde(default, deserialize_with = "count_or_zero")]
    reasoning_tokens: u64,
}

/// Deserialize an advisory token count leniently.
///
/// The count is optional and advisory; a server that emits a
/// non-numeric placeholder reads as zero instead of dropping the
/// whole usage report it rides in.
///
/// # Errors
///
/// Propagates the deserializer's own error only for a shape serde
/// cannot hand over at all; a present-but-unparseable value is
/// converted to zero, never an error.
fn count_or_zero<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(serde_json::Value::deserialize(deserializer)?
        .as_u64()
        .unwrap_or(0))
}

impl From<&OpenAiUsage> for Usage {
    fn from(u: &OpenAiUsage) -> Self {
        let cached = u
            .prompt_tokens_details
            .as_ref()
            .map_or(0, |d| u32::try_from(d.cached_tokens).unwrap_or(u32::MAX));
        let reasoning = u
            .completion_tokens_details
            .as_ref()
            .map_or(0, |d| u32::try_from(d.reasoning_tokens).unwrap_or(u32::MAX));
        Usage::new(
            u32::try_from(u.prompt_tokens).unwrap_or(u32::MAX),
            u32::try_from(u.completion_tokens).unwrap_or(u32::MAX),
        )
        .with_cached_input(cached)
        .with_reasoning(reasoning)
    }
}

/// Incremental content delivered by one chunk.
///
/// Mirrors the `delta` object in OpenAI's streaming protocol. Every
/// field is optional because a single chunk typically populates only
/// the field it is extending (text content, reasoning, or a tool call).
#[derive(Deserialize)]
struct OpenAiDelta {
    /// Incremental assistant text for this chunk.
    ///
    /// Concatenated across chunks to reconstruct the full message body.
    content: Option<String>,

    /// Incremental chain-of-thought / reasoning text.
    ///
    /// Some models (e.g. o1-style reasoning models) emit their private
    /// reasoning here under `reasoning_content`; the `reasoning` alias
    /// covers providers that use the shorter key.
    #[serde(alias = "reasoning")]
    reasoning_content: Option<String>,

    /// Incremental tool-call fragments for this chunk.
    ///
    /// Tool calls arrive across multiple chunks keyed by `index`; the
    /// [`StreamEmitter`] accumulates them per index until each call's
    /// arguments are complete.
    tool_calls: Option<Vec<OpenAiToolCallDelta>>,

    /// Citations a web-search turn attaches to this chunk, each whole.
    ///
    /// Forwarded as provider events the moment they arrive; the wire gives
    /// an annotation no index of its own.
    #[serde(default)]
    annotations: Option<Vec<Value>>,
}

/// Incremental fragment of a single tool call within a chunk.
///
/// OpenAI streams tool calls in pieces: the first chunk for a given
/// `index` carries the call `id` and function `name`, subsequent chunks
/// append to `arguments`. The [`StreamEmitter`] reassembles these per
/// index.
#[derive(Deserialize)]
struct OpenAiToolCallDelta {
    /// Server-assigned identifier for the tool call.
    ///
    /// Present only on the first chunk for this `index`; continuation
    /// chunks omit it. The emitter latches it on the first chunk and
    /// forwards it as the call id so the host can match the result
    /// later. Defaults to `None` when the server omits the field.
    #[serde(default)]
    id: Option<String>,

    /// Position of this tool call in the request's tool list.
    ///
    /// Used to correlate fragments across chunks — chunks with the same
    /// `index` belong to the same tool call.
    index: usize,

    /// Function name and accumulated arguments for this tool call.
    ///
    /// `None` on chunks that carry no function update (for example a
    /// chunk that only extends a different tool call's `arguments`).
    /// When present, the inner [`OpenAiToolCallFunction`] holds either
    /// the function `name` (first chunk for this `index`) or a fragment
    /// of the JSON `arguments` (subsequent chunks) — the
    /// [`StreamEmitter`] reassembles both per index.
    #[serde(default)]
    function: Option<OpenAiToolCallFunction>,
}

/// Name and arguments of a tool call, as carried by an [`OpenAiToolCallDelta`].
///
/// The `name` arrives on the first chunk for a tool call; `arguments`
/// is a JSON string that may itself arrive in fragments across several
/// chunks and must be concatenated before parsing.
#[derive(Deserialize, Default)]
struct OpenAiToolCallFunction {
    /// Accumulated JSON arguments for the tool call.
    ///
    /// A partial JSON string that grows across chunks; the emitter
    /// buffers it per `index` and hands the complete string to the
    /// caller once the part stops.
    #[serde(default)]
    arguments: String,

    /// Fully-qualified name of the tool to invoke.
    ///
    /// Matches the `name` the tool was registered under in the request's
    /// `tools` array. Arrives on the first chunk for a given `index`
    /// only; continuation chunks for the same call omit it, so the
    /// emitter latches this value on the first chunk and ignores it on
    /// later ones. Defaults to `None` when the server omits the field.
    #[serde(default)]
    name: Option<String>,
}

/// The reasoning lane's think-close boundary state.
///
/// Tracks whether [`THINK_CLOSE_TAG`](self) has already split the
/// reasoning stream — see
/// [`reasoning_boundary`](StreamEmitter::reasoning_boundary) for the
/// routing each state performs.
#[derive(Default)]
enum ReasoningBoundary {
    /// The boundary has not fired; fragments scan for the tag.
    ///
    /// The default state: reasoning bytes append to the pending buffer
    /// and re-scan for [`THINK_CLOSE_TAG`] on every fragment, emitting
    /// everything the tag cannot complete as thinking.
    #[default]
    Pending,

    /// The boundary fired; every later reasoning fragment is content.
    ///
    /// The terminal state, set once and never cleared: post-boundary
    /// `reasoning_content` bytes route to the text lane, and a second
    /// close tag in that stream stays literal text.
    Crossed,
}

/// Whether a content lane (text or thinking) currently has an open part.
///
/// [`StreamEmitter`] separates assistant text and model reasoning into two
/// independent lanes, each opened with a [`PartStart`](StreamEvent::PartStart)
/// on its first non-empty fragment and closed with a
/// [`PartStop`](StreamEvent::PartStop) when the lane switches or the stream
/// finishes. Only one lane may be open at a time — the emitter emits a
/// `PartStop` for the active lane before opening the other — so this enum
/// tracks the open/closed state of each lane without a bare `bool`.
#[derive(Default)]
enum PartLane {
    /// No part is open for this lane.
    ///
    /// The default state before the stream delivers any content for the
    /// lane, and the state it returns to once a part has been closed.
    #[default]
    Closed,

    /// A part is open and accumulating deltas.
    ///
    /// Set when the first non-empty fragment opens the lane; cleared when
    /// [`process_finish`](StreamEmitter::process_finish) emits the matching
    /// [`PartStop`](StreamEvent::PartStop).
    Open,
}

/// Stateful translator that converts a sequence of [`OpenAiChunk`]s
/// into [`StreamEvent`]s.
///
/// This encapsulates all the protocol-level bookkeeping:
/// - Emitting [`MessageStart`] once.
/// - Emitting [`PartStart`] / [`IndexedDelta`] for text and tool-call content.
/// - Emitting [`PartStop`] when parts finish.
/// - Emitting the final [`MessageDelta`] with a stop reason.
///
/// Splitting this out from the `try_stream!` macro body makes the
/// translation logic testable without a live network connection.
#[derive(Default)]
struct StreamEmitter {
    /// Whether [`StreamEvent::MessageStart`] has been emitted for the
    /// current stream.
    ///
    /// The first chunk carries the message `id` and `model`; the emitter
    /// forwards these once as a `MessageStart` and never again, so chunks
    /// arriving later in the stream are treated as content only.
    started: bool,

    /// Whether the text content part is currently open.
    ///
    /// OpenAI streams assistant text as a sequence of `delta.content`
    /// fragments on the first choice. The emitter opens a text part with
    /// [`StreamEvent::PartStart`] on the first non-empty fragment and
    /// tracks the open state so [`process_finish`](Self::process_finish)
    /// emits exactly one [`StreamEvent::PartStop`] to close it.
    text: PartLane,

    /// Whether the reasoning (thinking) content part is currently open.
    ///
    /// Reasoning models stream reasoning via `delta.reasoning_content` (or its
    /// alias `delta.reasoning`). The emitter opens a thinking part on the
    /// first non-empty fragment and closes it in `process_finish`, symmetric
    /// to the text lane.
    thinking: PartLane,

    /// Reasoning-lane bytes withheld pending a think-close tag verdict.
    ///
    /// Fragments append here until a [`THINK_CLOSE_TAG`] find (or its
    /// impossibility) resolves them: a complete find splits the buffer
    /// at the tag, while a miss emits everything except the suffix that
    /// could still grow into the tag across the next delta boundary.
    /// Empty once the boundary has fired or the stream ended cleanly.
    reasoning_pending: String,

    /// The reasoning lane's think-close boundary state.
    ///
    /// [`Pending`](ReasoningBoundary::Pending) until the first
    /// [`THINK_CLOSE_TAG`] find; [`Crossed`](ReasoningBoundary::Crossed)
    /// after it, routing every later reasoning fragment to the text
    /// lane as content — a pass-through server keeps streaming the
    /// post-thinking generation down the same field. A second close
    /// tag after the crossing stays literal text.
    reasoning_boundary: ReasoningBoundary,

    /// Tool-call indices that have already had their
    /// [`StreamEvent::PartStart`] emitted.
    ///
    /// OpenAI streams a single tool call across many chunks, all sharing
    /// the same `index`: the first carries the call `id` and function
    /// `name`, and every later chunk carries only an `arguments`
    /// fragment (still under `function`). Gating `PartStart` on
    /// `function.is_some()` would re-emit it on every fragment and wipe
    /// the accumulator's buffered arguments. Tracking seen indices lets
    /// the emitter open each part exactly once.
    seen_tool_indices: Vec<usize>,

    /// Number of tool-call parts currently open.
    ///
    /// Each distinct tool `index` opens one tool part via
    /// [`StreamEvent::PartStart`]. The counter drives the matching batch
    /// of `PartStop` emissions on finish (one per open tool) so callers
    /// see balanced part lifecycles.
    open_tool_count: usize,

    /// Whether the terminal stop signal has been processed.
    ///
    /// Set by [`process_finish`](Self::process_finish) when a
    /// `finish_reason` arrives. Guards against emitting a second
    /// [`StreamEvent::MessageDelta`] if the stream delivers a duplicate
    /// finish chunk, and against `finish` appending a spurious
    /// [`StreamEvent::MessageStop`] after the stream already terminated.
    finished: bool,

    /// Whether the provider signalled the end of the stream.
    ///
    /// Set when the SSE `[DONE]` sentinel is read (the stream loop marks
    /// it) or a `finish_reason` was processed. [`finish`](Self::finish)
    /// completes the stream with a [`StreamEvent::MessageStop`] only
    /// when the provider actually terminated it — a bare EOF without
    /// either signal is a truncated stream, surfaced to the handler by
    /// the *absence* of the stop rather than papered over with a
    /// synthetic one.
    done: bool,

    /// The stop reason captured by [`process_finish`](Self::process_finish),
    /// deferred until the usage chunk arrives or [`finish`](Self::finish)
    /// flushes it.
    ///
    /// OpenAI streams usage on a separate final chunk *after* the
    /// `finish_reason` chunk (when `stream_options.include_usage` is set).
    /// Rather than emit a `MessageDelta` immediately on `finish_reason` and
    /// lose the usage, the emitter stores the stop reason here and emits the
    /// `MessageDelta` once usage is known — either from the usage chunk or
    /// when [`finish`](Self::finish) flushes pending state at stream end.
    pending_stop_reason: Option<StreamStopReason>,

    /// Token usage captured from the final usage chunk, if the request
    /// set `stream_options.include_usage`.
    ///
    /// `None` until the usage chunk arrives. When `finish` flushes the
    /// deferred `MessageDelta`, this is converted to `Some(Usage)` (or left
    /// as `None` if the provider never sent usage).
    pending_usage: Option<Usage>,

    /// The mid-stream error recorded from an [`OpenAiStreamError`]
    /// payload, if the stream delivered one.
    ///
    /// First error wins: a second error payload is ignored. While set,
    /// [`finish`](Self::finish) returns this error instead of
    /// synthesizing a [`StreamEvent::MessageStop`], so a server-side
    /// failure never masquerades as a clean (truncated) completion.
    error: Option<ApiError>,

    /// Buffered [`StreamEvent`]s waiting to be yielded to the consumer.
    ///
    /// All event-producing methods push onto this queue via
    /// [`push`](Self::push); the stream loop reads them back through
    /// [`drain`](Self::drain) after each chunk so events are yielded
    /// promptly rather than buffered until stream end.
    pending: Vec<StreamEvent>,

    /// Annotations the stream has attached and not yet forwarded.
    ///
    /// Each complete the moment it arrived, but forwarded only at the
    /// finish, after every tool part has stopped: the accumulator appends a
    /// part when it stops, so an annotation forwarded while a tool part was
    /// still open would land ahead of the tool call in the assembled
    /// message, the reverse of the non-streaming shape. Held here in arrival
    /// order and emitted together, so the sequence is text, tool calls, then
    /// their citations.
    staged_annotations: Vec<Value>,
}

impl StreamEmitter {
    /// Process a single parsed OpenAI SSE chunk into stream events.
    ///
    /// On the first call, emits [`MessageStart`](StreamEvent::MessageStart)
    /// with the chunk's message ID and model. Then delegates to
    /// [`process_delta`](Self::process_delta) for text/tool-call deltas and
    /// [`process_finish`](Self::process_finish) for the terminal finish
    /// reason. Events accumulate in the internal queue until
    /// [`drain`](Self::drain) is called.
    fn process_chunk(&mut self, chunk: &OpenAiChunk) {
        if !self.started {
            self.started = true;
            self.push(StreamEvent::MessageStart(MessageStart {
                message: MessageMetadata {
                    id: chunk.id.clone(),
                    role: "assistant".into(),
                    model: chunk.model.clone(),
                },
            }));
        }

        if let Some(usage) = &chunk.usage {
            let typed = Usage::from(usage);
            if typed.input_tokens > 0 || typed.output_tokens > 0 {
                self.pending_usage = Some(typed);
            }
        }

        if let Some(choice) = chunk.choices.first() {
            if let Some(delta) = &choice.delta {
                self.process_delta(delta);
            }
            if let Some(reason) = &choice.finish_reason {
                self.process_finish(reason);
            }
        }

        if chunk.usage.is_some() {
            self.flush_message_delta();
        }
    }

    /// Translate a single delta object into text and/or reasoning events.
    ///
    /// If the delta carries non-empty `reasoning_content`, the reasoning
    /// lane processes first — a think-close tag inside the same delta
    /// emits its thinking and the post-boundary suffix before any
    /// content the delta also carries, so the streamed order matches
    /// the non-streaming assembly. If it carries non-empty `content`, a
    /// `PartStart` (on the first text delta) followed by
    /// `IndexedDelta(Text)` events are emitted. Switching lanes emits a
    /// `PartStop` for the previous lane first, keeping at most one
    /// content lane open — a lane left open behind a switch could later
    /// share its part index with a tool call and make closing
    /// ambiguous. If it carries `tool_calls`, delegates each to
    /// [`process_tool_call`](Self::process_tool_call).
    fn process_delta(&mut self, delta: &OpenAiDelta) {
        if let Some(reasoning) = &delta.reasoning_content
            && !reasoning.is_empty()
        {
            self.process_reasoning_fragment(reasoning);
        }

        if let Some(text) = &delta.content
            && !text.is_empty()
        {
            self.emit_text_fragment(text);
        }

        if let Some(tool_calls) = &delta.tool_calls {
            self.close_content_lanes();
            for tc in tool_calls {
                self.process_tool_call(tc);
            }
        }

        if let Some(annotations) = &delta.annotations {
            self.stage_annotations(annotations);
        }
    }

    /// Hold a delta's annotations until the stream finishes.
    ///
    /// The Chat Completions stream attaches a web-search turn's citations
    /// to a delta's `annotations`, each complete the moment it arrives.
    /// Only object annotations are held; an empty array, which the wire
    /// sends on chunks that carry none, changes nothing — in particular it
    /// does not close the content lanes, since a reasoning fragment ending
    /// in half the `</thinking>` delimiter must stay pending until the next
    /// fragment completes it or the stream ends. Nothing is forwarded here:
    /// see [`staged_annotations`](Self::staged_annotations) for why the
    /// finish is where they go.
    fn stage_annotations(&mut self, annotations: &[Value]) {
        self.staged_annotations.extend(
            annotations
                .iter()
                .filter(|annotation| annotation.is_object())
                .cloned(),
        );
    }

    /// Forward every held annotation as a whole provider event.
    ///
    /// Run at the finish, once the tool parts have stopped, so each lands
    /// after the tool call it cites in the assembled message — the order
    /// the non-streaming parser produces and the one a host reads a
    /// complete sequence in. The indices sit above every tool index the
    /// stream named, since the wire gives an annotation none.
    fn forward_staged_annotations(&mut self) {
        let base = self
            .seen_tool_indices
            .iter()
            .copied()
            .max()
            .map_or(0, |highest| highest.saturating_add(1));
        for (offset, annotation) in std::mem::take(&mut self.staged_annotations)
            .into_iter()
            .enumerate()
        {
            let index = base.saturating_add(offset);
            self.push(StreamEvent::PartStart(PartStart {
                index,
                part: Some(provider_event_annotation(&annotation)),
            }));
            self.push(StreamEvent::PartStop { index: Some(index) });
        }
    }

    /// Route one reasoning-lane fragment through the think-close boundary.
    ///
    /// The reasoning lane's fragment-first seam: before the boundary has
    /// fired, bytes append to [`reasoning_pending`](Self::reasoning_pending)
    /// and re-scan for [`THINK_CLOSE_TAG`] — a complete find splits the
    /// buffer at the tag (the prefix emits as thinking, the suffix as
    /// content, the tag itself is a boundary and never stored), while a
    /// miss emits everything except a held-back suffix that could still
    /// grow into the tag across a delta boundary. After the boundary has
    /// fired, every fragment is content — a pass-through server keeps
    /// streaming the post-thinking generation down the same field, and
    /// a second close tag in that stream stays literal text. While a
    /// tool call holds the thinking lane's wire index, the whole
    /// fragment holds instead: emitting would open the thinking lane at
    /// an index the accumulator routes to the open tool slot, and the
    /// lane-closure stop would close that slot. The hold releases at
    /// finish, after the tool slots have closed and the flush resolves
    /// the boundary over the held bytes.
    fn process_reasoning_fragment(&mut self, fragment: &str) {
        if matches!(self.reasoning_boundary, ReasoningBoundary::Crossed) {
            self.emit_text_fragment(fragment);
            return;
        }
        self.reasoning_pending.push_str(fragment);
        if self.seen_tool_indices.contains(&THINKING_PART_INDEX) {
            return;
        }
        let Some(index) = self.reasoning_pending.find(THINK_CLOSE_TAG) else {
            let held = held_tag_prefix_len(&self.reasoning_pending);
            let split = self.reasoning_pending.len().saturating_sub(held);
            let (emit, keep) = self.reasoning_pending.split_at(split);
            let emit = emit.to_string();
            self.reasoning_pending = keep.to_string();
            self.emit_thinking_fragment(&emit);
            return;
        };
        let (prefix, rest) = self.reasoning_pending.split_at(index);
        let suffix = rest.split_at(THINK_CLOSE_TAG.len()).1;
        let prefix = prefix.to_string();
        let suffix = suffix.to_string();
        self.reasoning_pending.clear();
        self.reasoning_boundary = ReasoningBoundary::Crossed;
        self.emit_thinking_fragment(&prefix);
        self.emit_text_fragment(&suffix);
    }

    /// Emit one fragment into the thinking lane.
    ///
    /// Opens the lane on the first non-empty fragment (closing an open
    /// text lane first, keeping one content lane open at a time) and
    /// forwards the bytes as a [`Thinking`](crate::stream::DeltaPart::Thinking)
    /// delta. Empty fragments are dropped — a lane never opens for
    /// nothing, so a boundary at the very start of the generation
    /// leaves the thinking part absent rather than empty.
    fn emit_thinking_fragment(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if matches!(self.text, PartLane::Open) {
            self.text = PartLane::Closed;
            self.push(StreamEvent::PartStop {
                index: Some(TEXT_PART_INDEX),
            });
        }
        if matches!(self.thinking, PartLane::Closed) {
            self.thinking = PartLane::Open;
            self.push(StreamEvent::PartStart(PartStart {
                index: THINKING_PART_INDEX,
                part: None,
            }));
        }
        self.push(StreamEvent::IndexedDelta(IndexedDelta {
            index: THINKING_PART_INDEX,
            delta: DeltaPart::Thinking {
                text: text.to_string(),
                signature: None,
                redacted: None,
            },
        }));
    }

    /// Emit one fragment into the text lane.
    ///
    /// Opens the lane on the first non-empty fragment (closing an open
    /// thinking lane first, keeping one content lane open at a time) and
    /// forwards the bytes as a [`Text`](crate::stream::DeltaPart::Text)
    /// delta. Empty fragments are dropped. Both the `content` field and
    /// post-boundary reasoning route through here, so the two sources
    /// share one content lane.
    fn emit_text_fragment(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if matches!(self.thinking, PartLane::Open) {
            self.thinking = PartLane::Closed;
            self.push(StreamEvent::PartStop {
                index: Some(THINKING_PART_INDEX),
            });
        }
        if matches!(self.text, PartLane::Closed) {
            self.text = PartLane::Open;
            self.push(StreamEvent::PartStart(PartStart {
                index: TEXT_PART_INDEX,
                part: Some(MessagePart::text("")),
            }));
        }
        self.push(StreamEvent::IndexedDelta(IndexedDelta {
            index: TEXT_PART_INDEX,
            delta: DeltaPart::Text {
                text: text.to_string(),
            },
        }));
    }

    /// Flush unresolved reasoning bytes as thinking.
    ///
    /// The stream ended before the pending suffix resolved into (or
    /// ruled out) a tag: the bytes are reasoning under the
    /// no-close-tag rule, so they emit into the thinking lane before
    /// the lanes close. A suffix held past open tool calls may carry a
    /// complete tag — the boundary resolves here over the held bytes,
    /// splitting prefix thinking from suffix content exactly as the
    /// live scan would have. After the boundary has fired the buffer
    /// is empty by construction, and an empty fragment is dropped —
    /// the flush is a no-op there. Every call site runs after any open
    /// tool slots have closed, so the flushed thinking lane never
    /// shares its index with a tool call.
    fn flush_reasoning_pending(&mut self) {
        let pending = std::mem::take(&mut self.reasoning_pending);
        if pending.is_empty() {
            return;
        }
        if let Some((before, after)) = split_reasoning_at_close(&pending) {
            self.reasoning_boundary = ReasoningBoundary::Crossed;
            self.emit_thinking_fragment(before);
            self.emit_text_fragment(after);
            return;
        }
        self.emit_thinking_fragment(&pending);
    }

    /// Close the open text and thinking lanes, if any.
    ///
    /// Called before the first tool [`PartStart`](StreamEvent::PartStart) of
    /// a chunk and at finish: wire tool-call indices and the content-lane
    /// indices overlap (a text lane at part index 0 versus a first tool call
    /// at wire index 0), so an open content lane at tool time would share its
    /// index with a tool lane. Each stop names the lane it closes. Any
    /// held-back reasoning suffix flushes into the thinking lane first,
    /// while that lane is still legitimately open — flushing later (at
    /// finish, after tool lanes opened) would re-open the thinking lane at
    /// an index a tool call may already hold, and the accumulator's
    /// index-named [`PartStop`](StreamEvent::PartStop) would close the tool
    /// slot instead. When a tool call already holds the thinking index, the
    /// flush defers: the suffix stays pending until
    /// [`process_finish`](Self::process_finish) closes the tool slots and
    /// flushes it behind them, so the flushed lane never shares its index
    /// with an open tool call.
    fn close_content_lanes(&mut self) {
        if !self.seen_tool_indices.contains(&THINKING_PART_INDEX) {
            self.flush_reasoning_pending();
        }
        if matches!(self.text, PartLane::Open) {
            self.text = PartLane::Closed;
            self.push(StreamEvent::PartStop {
                index: Some(TEXT_PART_INDEX),
            });
        }
        if matches!(self.thinking, PartLane::Open) {
            self.thinking = PartLane::Closed;
            self.push(StreamEvent::PartStop {
                index: Some(THINKING_PART_INDEX),
            });
        }
    }

    /// Handle a single tool-call delta from the stream.
    ///
    /// OpenAI streams one tool call across many chunks that share an
    /// `index`: the first carries the call `id` and function `name`
    /// under `function`; every later chunk carries only an `arguments`
    /// fragment (still under `function`). The emitter opens the part
    /// with [`StreamEvent::PartStart`] exactly once per `index` (on the
    /// first chunk it sees for that index), then forwards every
    /// non-empty `arguments` fragment as an
    /// [`InputJson`](crate::stream::DeltaPart::InputJson) delta so the
    /// caller can concatenate them into the full JSON input.
    fn process_tool_call(&mut self, tc: &OpenAiToolCallDelta) {
        if tc.function.is_some() && !self.seen_tool_indices.contains(&tc.index) {
            self.seen_tool_indices.push(tc.index);
            self.push(StreamEvent::PartStart(PartStart {
                index: tc.index,
                part: Some(MessagePart::ToolCall {
                    id: tc.id.clone().unwrap_or_default(),
                    name: tc
                        .function
                        .as_ref()
                        .and_then(|f| f.name.clone())
                        .unwrap_or_default(),
                    input: Value::Null,
                    signature: None,
                }),
            }));
            self.open_tool_count = self.open_tool_count.saturating_add(1);
        }

        if let Some(func) = &tc.function
            && !func.arguments.is_empty()
        {
            self.push(StreamEvent::IndexedDelta(IndexedDelta {
                index: tc.index,
                delta: DeltaPart::InputJson {
                    partial_json: func.arguments.clone(),
                },
            }));
        }
    }

    /// Handle a finish reason, closing open parts and deferring the
    /// `MessageDelta`.
    ///
    /// Closes any open text parts and tool-call parts with
    /// [`PartStop`](StreamEvent::PartStop), then stores the mapped
    /// [`StreamStopReason`] as pending. The [`MessageDelta`] is not emitted
    /// here — it is deferred until the usage chunk arrives (when
    /// `stream_options.include_usage` is set) or flushed by
    /// [`finish`](Self::finish) at stream end, so the `MessageDelta` carries
    /// both the stop reason and the usage in one event. A reasoning suffix
    /// held past open tool calls flushes after those slots close, and the
    /// lanes it opened — thinking prefix, text suffix — close with them,
    /// so no part reaches [`MessageStop`](StreamEvent::MessageStop) still
    /// open. Maps `"tool_calls"`
    /// → [`ToolCall`](StreamStopReason::ToolCall), `"length"` →
    /// [`MaxTokens`](StreamStopReason::MaxTokens), and anything else via
    /// [`StreamStopReason::from_api_str`]. No-ops if already finished.
    fn process_finish(&mut self, reason: &str) {
        if self.finished {
            return;
        }
        self.finished = true;

        self.close_content_lanes();
        let open_tool_indices: Vec<usize> = self
            .seen_tool_indices
            .iter()
            .take(self.open_tool_count)
            .copied()
            .collect();
        for index in open_tool_indices {
            self.push(StreamEvent::PartStop { index: Some(index) });
        }
        if !self.reasoning_pending.is_empty() {
            self.flush_reasoning_pending();
            self.close_content_lanes();
        }
        self.forward_staged_annotations();

        let stop_reason = match reason {
            "tool_calls" => StreamStopReason::ToolCall,
            "length" => StreamStopReason::MaxTokens,
            other => StreamStopReason::from_api_str(other).unwrap_or(StreamStopReason::EndTurn),
        };
        self.pending_stop_reason = Some(stop_reason);
    }

    /// Emit the deferred [`MessageDelta`](StreamEvent::MessageDelta), if one
    /// is pending.
    ///
    /// Called by [`process_chunk`](Self::process_chunk) when the usage chunk
    /// arrives, and by [`finish`](Self::finish) as a last resort. Emits the
    /// `MessageDelta` carrying the pending stop reason and whatever usage has
    /// been captured so far, then clears the pending state so it fires at
    /// most once.
    fn flush_message_delta(&mut self) {
        if let Some(stop_reason) = self.pending_stop_reason.take() {
            self.push(StreamEvent::MessageDelta(MessageDelta {
                delta: MessageDeltaPayload {
                    stop_reason: Some(stop_reason.to_api_str().into()),
                },
                usage: self.pending_usage,
            }));
        }
    }

    /// Finalize the stream, emitting the terminal
    /// [`MessageStop`](StreamEvent::MessageStop) if one was started.
    ///
    /// A recorded mid-stream error is returned instead of any events:
    /// no synthetic `MessageStop` may dress a failed stream up as a
    /// clean, truncated completion. Flushes any deferred
    /// [`MessageDelta`](StreamEvent::MessageDelta) (when no usage chunk
    /// arrived), drains remaining pending events, and appends the stop
    /// **only when the provider terminated the stream** (a
    /// `finish_reason` was processed or the `[DONE]` sentinel was read):
    /// a bare EOF without either is a truncated stream, and the absence
    /// of the stop is what tells the handler so. Called exactly once at
    /// the end of the SSE stream.
    ///
    /// # Errors
    ///
    /// Returns the recorded mid-stream error, when one was recorded.
    fn finish(&mut self) -> Result<Vec<StreamEvent>, ApiError> {
        if let Some(err) = self.error.take() {
            return Err(err);
        }
        if self.done && !self.finished {
            self.process_finish("stop");
        }
        self.flush_message_delta();
        let mut out = self.drain();
        if self.started && (self.finished || self.done) {
            out.push(StreamEvent::MessageStop);
        }
        Ok(out)
    }

    /// Record a mid-stream error payload as the stream's terminal error.
    ///
    /// Mark the provider as having signalled the stream's end.
    ///
    /// Called by the stream loop when the SSE `[DONE]` sentinel is read;
    /// see [`done`](Self::done).
    fn mark_done(&mut self) {
        self.done = true;
    }

    /// Record the first classified mid-stream error as the stream's
    /// terminal error.
    ///
    /// First error wins: once one is recorded, later error payloads are
    /// ignored. The stream loop stops reading the SSE body right after
    /// calling this — the server may hold the errored connection open,
    /// and waiting for its EOF would delay the error
    /// [`finish`](Self::finish) already knows about.
    fn record_error(&mut self, payload: &OpenAiStreamError) {
        if self.error.is_none() {
            self.error = Some(payload.classify());
        }
    }

    /// Drain all pending events from the internal queue.
    ///
    /// Returns the accumulated [`StreamEvent`]s and clears the queue.
    /// Called by the stream loop after each chunk is processed so events
    /// are yielded promptly rather than buffered until stream end.
    fn drain(&mut self) -> Vec<StreamEvent> {
        std::mem::take(&mut self.pending)
    }

    /// Push an event onto the internal pending queue.
    ///
    /// The single write point — all methods (`process_delta`,
    /// `process_tool_call`, `process_finish`, `process_chunk`) funnel
    /// through here. Events are held until [`drain`](Self::drain) is called.
    fn push(&mut self, ev: StreamEvent) {
        self.pending.push(ev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{Message, MessagePart, Role, ToolContent};
    use crate::tool::ToolSchema;

    #[test]
    fn bearer_headers_are_marked_sensitive() {
        let header = bearer_header("sk-test").expect("a well-formed key builds a header");
        assert!(
            header.sensitive,
            "the bearer header carries the sensitivity marker so redaction layers skip the credential"
        );
        assert_eq!(
            header.name, "authorization",
            "it rides under the credential's name"
        );
        assert_eq!(
            header.value, "Bearer sk-test",
            "the header value is unchanged — only its sensitivity classification moves"
        );
        assert!(
            bearer_header("bad\nkey").is_err(),
            "a key that cannot form a header value fails loudly, as the completions path always did"
        );
    }

    #[test]
    fn openai_emitter_part_lane_default_closed() {
        let em = StreamEmitter::default();
        assert!(
            matches!(em.text, PartLane::Closed) && matches!(em.thinking, PartLane::Closed),
            "both content lanes must start closed"
        );
    }

    #[test]
    fn request_body_includes_system_message_first() {
        let msgs = vec![Message::user("hello")];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            Some("be brief"),
            None,
            None,
            &ToolConstraint::None,
            false,
        );
        let json = body.to_json(true);

        let messages = json["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[0]["content"], "be brief");
        assert_eq!(messages[1]["role"], "user");
    }

    #[test]
    fn request_body_without_system() {
        let msgs = vec![Message::user("hi")];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        );
        let json = body.to_json(false);

        let messages = json["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
    }

    #[test]
    fn request_body_stream_flag_toggles() {
        let msgs = vec![Message::user("hi")];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        );

        assert_eq!(body.to_json(true)["stream"], true);
        assert_eq!(body.to_json(false)["stream"], false);
    }

    #[test]
    fn request_body_streaming_includes_usage_option() {
        let msgs = vec![Message::user("hi")];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        );

        assert_eq!(body.to_json(true)["stream_options"]["include_usage"], true);
    }

    #[test]
    fn request_body_non_streaming_omits_usage_option() {
        let msgs = vec![Message::user("hi")];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        );

        assert!(
            body.to_json(false).get("stream_options").is_none(),
            "stream_options should only be present when streaming"
        );
    }

    #[test]
    fn request_body_stream_usage_disabled_omits_stream_options() {
        let msgs = vec![Message::user("hi")];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        )
        .with_stream_usage(false);

        assert!(
            body.to_json(true).get("stream_options").is_none(),
            "stream_options should be absent when stream_usage is disabled"
        );
    }

    #[test]
    fn request_body_completion_knobs_absent_when_unset() {
        let msgs = vec![Message::user("hi")];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        );
        for stream in [true, false] {
            let json = body.to_json(stream);
            assert!(
                json.get("max_tokens").is_none(),
                "max_tokens must be omitted when unset (stream={stream})"
            );
            assert!(
                json.get("presence_penalty").is_none(),
                "presence_penalty must be omitted when unset (stream={stream})"
            );
            assert!(
                json.get("frequency_penalty").is_none(),
                "frequency_penalty must be omitted when unset (stream={stream})"
            );
        }
    }

    #[test]
    fn request_body_completion_knobs_round_trip() {
        let msgs = vec![Message::user("hi")];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        )
        .with_max_tokens(Some(8_192))
        .with_presence_penalty(Some(1.5_f32))
        .with_frequency_penalty(Some(0.5_f32));
        for stream in [true, false] {
            let json = body.to_json(stream);
            assert_eq!(
                json["max_tokens"], 8_192,
                "max_tokens rides the wire with the configured value (stream={stream})"
            );
            assert_eq!(
                json["presence_penalty"], 1.5,
                "presence_penalty rides the wire with the configured value (stream={stream})"
            );
            assert_eq!(
                json["frequency_penalty"], 0.5,
                "frequency_penalty rides the wire with the configured value (stream={stream})"
            );
        }
    }

    #[test]
    fn builder_completion_knobs_default_none_and_later_call_wins() {
        let unbuilt = OpenAiClientBuilder::default();
        assert!(
            unbuilt.max_tokens.is_none()
                && unbuilt.presence_penalty.is_none()
                && unbuilt.frequency_penalty.is_none(),
            "an untouched builder carries no completion or sampling knobs"
        );
        let client = OpenAiClientBuilder::default()
            .with_api_key("sk-test")
            .with_model("gpt-4o")
            .with_max_tokens(32_768)
            .with_max_tokens(8_192)
            .with_presence_penalty(1.5_f32)
            .with_frequency_penalty(0.25_f32)
            .build()
            .expect("a keyed builder builds");
        assert_eq!(
            client.max_tokens,
            Some(8_192),
            "the later with_max_tokens call wins, matching the family's builder convention"
        );
        assert_eq!(client.presence_penalty, Some(1.5_f32));
        assert_eq!(client.frequency_penalty, Some(0.25_f32));
    }

    #[test]
    fn builder_rejects_non_finite_sampling_knobs() {
        // A NaN or infinite penalty serializes as JSON null — a silent
        // omission on the wire — so the builder refuses the value up
        // front rather than dropping the knob the host asked for.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let presence = OpenAiClientBuilder::default()
                .with_api_key("sk-test")
                .with_presence_penalty(bad)
                .build();
            assert!(
                presence.is_err(),
                "a non-finite presence_penalty ({bad}) must fail the build"
            );
            let frequency = OpenAiClientBuilder::default()
                .with_api_key("sk-test")
                .with_frequency_penalty(bad)
                .build();
            assert!(
                frequency.is_err(),
                "a non-finite frequency_penalty ({bad}) must fail the build"
            );
        }
        let finite = OpenAiClientBuilder::default()
            .with_api_key("sk-test")
            .with_presence_penalty(-2.0_f32)
            .with_frequency_penalty(2.0_f32)
            .build();
        assert!(
            finite.is_ok(),
            "finite values at the documented range edges build fine"
        );
    }

    #[test]
    #[cfg(feature = "ollama")]
    fn ollama_constructor_disables_stream_usage() {
        let client = crate::provider::ollama("test-model").unwrap();
        assert!(
            !client.stream_usage,
            "ollama() should disable stream_usage for compatibility"
        );
    }

    #[test]
    fn default_builder_enables_stream_usage() {
        let client = OpenAiClient::builder()
            .with_api_key("test")
            .build()
            .unwrap();
        assert!(
            client.stream_usage,
            "default builder should enable stream_usage"
        );
    }

    #[test]
    fn emitter_usage_chunk_after_finish_carries_usage_in_delta() {
        let mut em = StreamEmitter::default();

        let text = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&text);
        em.drain();

        let finish = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"stop"}]}"#,
        )
        .unwrap();
        em.process_chunk(&finish);
        em.drain();

        let usage_chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
        )
        .unwrap();
        em.process_chunk(&usage_chunk);
        let events = em.drain();

        let delta = events.iter().find_map(|e| match e {
            StreamEvent::MessageDelta(md) => Some(md),
            _ => None,
        });
        let delta = delta.expect("MessageDelta from usage chunk");
        assert_eq!(delta.delta.stop_reason.as_deref(), Some("end_turn"));
        let usage = delta.usage.expect("usage should be present");
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 5);
    }

    #[test]
    fn emitter_finish_without_usage_chunk_emits_delta_with_none_usage() {
        let mut em = StreamEmitter::default();

        let text = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&text);
        em.drain();

        let finish = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"stop"}]}"#,
        )
        .unwrap();
        em.process_chunk(&finish);
        em.drain();

        let events = em.finish().unwrap();
        let delta = events.iter().find_map(|e| match e {
            StreamEvent::MessageDelta(md) => Some(md),
            _ => None,
        });
        let delta = delta.expect("MessageDelta from finish");
        assert_eq!(delta.delta.stop_reason.as_deref(), Some("end_turn"));
        assert!(delta.usage.is_none());
    }

    /// Feed raw SSE chunk fixtures through the emitter and build the message.
    ///
    /// The think-boundary classification tests replay chunk sequences the
    /// way the stream loop delivers them — parse, process, drain per chunk
    /// — and observe exactly the [`Message`] a consumer's accumulator
    /// would build, so the assertions speak in stored parts, not events.
    fn message_from_reasoning_chunks(chunks: &[&str]) -> Message {
        let mut emitter = StreamEmitter::default();
        let mut events = Vec::new();
        for raw in chunks {
            let chunk = OpenAiChunk::parse(raw).expect("fixture chunk parses");
            emitter.process_chunk(&chunk);
            events.extend(emitter.drain());
        }
        emitter.mark_done();
        events.extend(emitter.finish().expect("a clean fixture finishes"));
        let mut accumulator = crate::stream::StreamAccumulator::new();
        for event in events {
            accumulator
                .process(&event)
                .expect("fixture event accumulates");
        }
        accumulator.build()
    }

    /// A reasoning-delta chunk fixture carrying `fragment`.
    fn reasoning_chunk(fragment: &str) -> String {
        format!(
            r#"{{"id":"c1","model":"gpt-4o","choices":[{{"delta":{{"reasoning_content":{fragment}}},"finish_reason":null}}]}}"#,
            fragment = serde_json::json!(fragment)
        )
    }

    #[test]
    fn stream_same_delta_reasoning_close_orders_thinking_before_content() {
        // One delta carrying both lanes: the reasoning fragment ends
        // with the close tag and the delta also carries content. The
        // reasoning boundary processes first, so the pre-boundary
        // thinking emits before the content — the streamed order the
        // non-streaming assembly always produced.
        let both_lanes = format!(
            r#"{{"id":"c1","model":"gpt-4o","choices":[{{"delta":{{"reasoning_content":{},"content":" world"}},"finish_reason":null}}]}}"#,
            serde_json::json!("plan</think>Hello")
        );
        let message = message_from_reasoning_chunks(&[&both_lanes]);
        let lanes: Vec<&str> = message
            .parts
            .iter()
            .filter_map(|part| match part {
                MessagePart::Thinking { text, .. } | MessagePart::Text { text } => {
                    Some(text.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            lanes,
            vec!["plan", "Hello world"],
            "the thinking lane precedes the content a shared delta carries"
        );
    }

    #[test]
    fn stream_held_reasoning_flushes_before_tool_lanes_keep_wire_order() {
        // The held-back suffix of an unresolved tag prefix must leave
        // the thinking lane while that lane is still open — before any
        // tool PartStart — or the finish-time flush would re-open
        // thinking at an index a parallel tool call already holds and
        // the index-named PartStop would close the tool slot instead.
        // One thinking part carrying the whole reasoning text, and the
        // tool calls in their wire order, is the assembled shape.
        let message = message_from_reasoning_chunks(&[
            &reasoning_chunk("abc"),
            &reasoning_chunk("</thi"),
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"first","arguments":""}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b","function":{"name":"second","arguments":""}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ]);
        let thinking: Vec<String> = message
            .parts
            .iter()
            .filter_map(|part| match part {
                MessagePart::Thinking { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            thinking,
            vec!["abc</thi".to_string()],
            "the held suffix joins the open thinking part, never a second one"
        );
        let calls: Vec<String> = message
            .tool_call_parts()
            .into_iter()
            .map(|(_id, tool, _input)| tool.to_string())
            .collect();
        assert_eq!(
            calls,
            vec!["first".to_string(), "second".to_string()],
            "parallel tool calls keep their wire order, unharmed by the flush"
        );
    }

    #[test]
    fn stream_held_reasoning_after_an_open_tool_call_keeps_the_call_intact() {
        // A held suffix can outlive a tool start: the reasoning fragment
        // arrives without tool_calls, so no lane closure runs and the tool
        // slot at the thinking index stays open. The flush must then defer
        // past that slot — closing it at flush time would end the call
        // before its remaining arguments arrive and orphan them — and the
        // finish-time flush behind the tool stops is where it lands. The
        // call parses from its complete arguments, and the suffix joins the
        // thinking lane once the slot is gone.
        let message = message_from_reasoning_chunks(&[
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_a","function":{"name":"run","arguments":"{\"a\""}}]},"finish_reason":null}]}"#,
            &reasoning_chunk("abc</thi"),
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":": 1}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ]);
        let calls: Vec<(String, Value)> = message
            .tool_call_parts()
            .into_iter()
            .map(|(_id, tool, input)| (tool.to_string(), input.clone()))
            .collect();
        assert_eq!(
            calls,
            vec![("run".to_string(), serde_json::json!({"a": 1})),],
            "the deferred flush leaves the open tool call whole — its arguments parse"
        );
        let thinking: Vec<String> = message
            .parts
            .iter()
            .filter_map(|part| match part {
                MessagePart::Thinking { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            thinking,
            vec!["abc</thi".to_string()],
            "the held suffix still reaches the thinking lane once the tool slot is closed"
        );
    }

    #[test]
    fn stream_held_suffix_with_a_complete_tag_releases_as_content_and_stops() {
        // A suffix held past an open tool call can carry the COMPLETE
        // boundary: the finish-time flush resolves it — prefix thinking,
        // suffix content — and both lanes must close, or the text suffix
        // never receives a PartStop and the accumulator drops the still-
        // open part when the message builds.
        let message = message_from_reasoning_chunks(&[
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_a","function":{"name":"run","arguments":"{\"a\": 1}"}}]},"finish_reason":null}]}"#,
            &reasoning_chunk("abc</think>visible tail"),
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ]);
        let calls: Vec<(String, Value)> = message
            .tool_call_parts()
            .into_iter()
            .map(|(_id, tool, input)| (tool.to_string(), input.clone()))
            .collect();
        assert_eq!(
            calls,
            vec![("run".to_string(), serde_json::json!({"a": 1})),],
            "the deferred flush leaves the open tool call whole"
        );
        let thinking: Vec<String> = message
            .parts
            .iter()
            .filter_map(|part| match part {
                MessagePart::Thinking { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            thinking,
            vec!["abc".to_string()],
            "the pre-tag bytes stay thinking when the held bytes resolve the boundary"
        );
        assert_eq!(
            message.text_content(),
            "visible tail",
            "the post-tag suffix keeps its lane open through to a PartStop and lands as content"
        );
    }

    #[test]
    fn stream_leading_think_close_stores_content_not_thinking() {
        let stanza = "<tool_call><function=Bash><parameter=command>true\n</parameter></function></tool_call>";
        let message = message_from_reasoning_chunks(&[
            &reasoning_chunk("</think>"),
            &reasoning_chunk("here is the real answer. "),
            &reasoning_chunk(stanza),
            &reasoning_chunk(stanza),
        ]);
        assert!(
            !message
                .parts
                .iter()
                .any(|part| matches!(part, MessagePart::Thinking { .. })),
            "a generation whose first tokens are the close tag stores no thinking part: {:?}",
            message.parts
        );
        let text = message.text_content();
        assert_eq!(
            text,
            format!("here is the real answer. {stanza}{stanza}"),
            "everything after the leading close tag is content, malformed stanzas included"
        );
    }

    #[test]
    fn stream_think_close_after_thinking_splits_lanes() {
        let message = message_from_reasoning_chunks(&[
            &reasoning_chunk("plan the answer first"),
            &reasoning_chunk("</think>"),
            &reasoning_chunk("the answer"),
        ]);
        let thinking = message
            .parts
            .iter()
            .find_map(|part| match part {
                MessagePart::Thinking { text, .. } => Some(text.clone()),
                _ => None,
            })
            .expect("a close tag after thinking text closes a real thinking part");
        assert_eq!(
            thinking, "plan the answer first",
            "the thinking part holds exactly the pre-close text"
        );
        assert_eq!(
            message.text_content(),
            "the answer",
            "the post-close text is content"
        );
    }

    #[test]
    fn stream_reasoning_without_close_tag_stays_thinking() {
        let message =
            message_from_reasoning_chunks(&[&reasoning_chunk("just musing, no boundary")]);
        assert_eq!(
            message.parts.len(),
            1,
            "a close-tag-free reasoning stream is one part"
        );
        assert!(matches!(
            message.parts.first(),
            Some(MessagePart::Thinking { text, .. }) if text == "just musing, no boundary"
        ));
    }

    #[test]
    fn stream_second_close_tag_is_inert_text() {
        let message = message_from_reasoning_chunks(&[
            &reasoning_chunk("a"),
            &reasoning_chunk("</think>"),
            &reasoning_chunk("b</think>c"),
        ]);
        assert!(matches!(
            message.parts.first(),
            Some(MessagePart::Thinking { text, .. }) if text == "a"
        ));
        assert_eq!(
            message.text_content(),
            "b</think>c",
            "an unmatched second close tag in content stays literal text"
        );
    }

    #[test]
    fn stream_close_tag_split_across_deltas_splits_lanes() {
        let message = message_from_reasoning_chunks(&[
            &reasoning_chunk("pre"),
            &reasoning_chunk("</th"),
            &reasoning_chunk("ink>"),
            &reasoning_chunk("post"),
        ]);
        assert!(matches!(
            message.parts.first(),
            Some(MessagePart::Thinking { text, .. }) if text == "pre"
        ));
        assert_eq!(
            message.text_content(),
            "post",
            "a close tag split across deltas still acts as the boundary"
        );
    }

    #[test]
    fn non_stream_leading_think_close_stores_content_not_thinking() {
        let stanza = "<tool_call><function=Bash><parameter=command>true\n</parameter></function></tool_call>";
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "reasoning_content": format!("</think>the real answer.{stanza}"),
                    "content": null
                },
                "finish_reason": "stop"
            }]
        });
        let response = OpenAiClient::build_response(&raw).expect("fixture response builds");
        assert!(
            !response
                .message
                .parts
                .iter()
                .any(|part| matches!(part, MessagePart::Thinking { .. })),
            "a leading close tag in non-stream reasoning stores no thinking part"
        );
        assert_eq!(
            response.message.text_content(),
            format!("the real answer.{stanza}"),
            "the post-tag reasoning text is the visible content"
        );
    }

    #[test]
    fn non_stream_think_close_splits_reasoning_and_merges_content() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "reasoning_content": "think a bit</think>the answer",
                    "content": " plus more"
                },
                "finish_reason": "stop"
            }]
        });
        let response = OpenAiClient::build_response(&raw).expect("fixture response builds");
        assert!(matches!(
            response.message.parts.first(),
            Some(MessagePart::Thinking { text, .. }) if text == "think a bit"
        ));
        assert_eq!(
            response.message.text_content(),
            "the answer plus more",
            "post-tag reasoning merges ahead of the content field"
        );
    }

    #[test]
    fn non_stream_second_close_tag_is_inert_text() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "reasoning_content": "a</think>b</think>c",
                    "content": null
                },
                "finish_reason": "stop"
            }]
        });
        let response = OpenAiClient::build_response(&raw).expect("fixture response builds");
        assert!(matches!(
            response.message.parts.first(),
            Some(MessagePart::Thinking { text, .. }) if text == "a"
        ));
        assert_eq!(
            response.message.text_content(),
            "b</think>c",
            "only the first close tag is a boundary"
        );
    }

    #[test]
    fn request_body_model_and_tools() {
        let msgs = vec![Message::user("hi")];
        let tools = vec![ToolSchema {
            tool: "echo".into(),
            description: "Echo".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }];
        let body = RequestBody::build(
            "my-model",
            &msgs,
            None,
            Some(&tools),
            None,
            &ToolConstraint::None,
            false,
        );
        let json = body.to_json(true);

        assert_eq!(json["model"], "my-model");
        let tools_arr = json["tools"].as_array().unwrap();
        assert_eq!(tools_arr.len(), 1);
        assert_eq!(tools_arr[0]["type"], "function");
        assert_eq!(tools_arr[0]["function"]["name"], "echo");
    }

    #[test]
    fn request_body_tools_absent_when_none() {
        let msgs = vec![Message::user("hi")];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        );
        let json = body.to_json(false);
        assert!(
            json.get("tools").is_none(),
            "tools key should be absent when no tools are set"
        );
    }

    #[test]
    fn convert_message_user_text() {
        let m = Message::user("hello world");
        let v = convert_message(&m, false).remove(0);
        assert_eq!(v["role"], "user");
        assert_eq!(v["content"], "hello world");
    }

    #[test]
    fn convert_message_assistant_text() {
        let m = Message::new(Role::Assistant, vec![MessagePart::text("hi there")]);
        let v = convert_message(&m, false).remove(0);
        assert_eq!(v["role"], "assistant");
        assert_eq!(v["content"], "hi there");
    }

    #[test]
    fn convert_message_assistant_tool_calls() {
        let m = Message::new(
            Role::Assistant,
            vec![MessagePart::ToolCall {
                id: "call_1".into(),
                name: "echo".into(),
                input: serde_json::json!({"message": "hi"}),
                signature: None,
            }],
        );
        let v = convert_message(&m, false).remove(0);
        assert_eq!(v["role"], "assistant");
        assert!(v["content"].is_null());
        let calls = v["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], "call_1");
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"]["name"], "echo");
        assert_eq!(
            calls[0]["function"]["arguments"].as_str().unwrap(),
            r#"{"message":"hi"}"#
        );
    }

    #[test]
    fn convert_message_tool_result() {
        let m = Message::new(
            Role::User,
            vec![MessagePart::ToolResult {
                call_id: "call_1".into(),
                name: "echo".into(),
                output: ToolContent::from_string("result text"),
                is_error: None,
                retention: None,
            }],
        );
        let v = convert_message(&m, false).remove(0);
        assert_eq!(v["role"], "tool");
        assert_eq!(v["tool_call_id"], "call_1");
        assert!(v["content"].is_string());
    }

    #[test]
    fn convert_message_multiple_tool_results_expand() {
        let m = Message::new(
            Role::User,
            vec![
                MessagePart::ToolResult {
                    call_id: "call_1".into(),
                    name: "echo".into(),
                    output: ToolContent::from_string("a"),
                    is_error: None,
                    retention: None,
                },
                MessagePart::ToolResult {
                    call_id: "call_2".into(),
                    name: "echo".into(),
                    output: ToolContent::from_string("b"),
                    is_error: None,
                    retention: None,
                },
            ],
        );
        let vs = convert_message(&m, false);
        assert_eq!(vs.len(), 2, "two tool results expand to two messages");
        assert_eq!(vs[0]["role"], "tool");
        assert_eq!(vs[0]["tool_call_id"], "call_1");
        assert_eq!(vs[1]["role"], "tool");
        assert_eq!(vs[1]["tool_call_id"], "call_2");
    }

    #[test]
    fn replayed_reasoning_rides_the_reasoning_content_field() {
        let m = Message::new(
            Role::Assistant,
            vec![
                MessagePart::Thinking {
                    text: "step 1".into(),
                    signature: Some("c2ln".into()),
                    redacted: None,
                },
                MessagePart::text("the answer"),
            ],
        );
        let vs = convert_message(&m, true);
        assert_eq!(vs.len(), 1, "one assistant message carries the parts");
        assert_eq!(
            vs[0]["reasoning_content"], "step 1",
            "replay joins the thinking text into the field"
        );
        assert_eq!(vs[0]["content"], "the answer");
    }

    #[test]
    fn a_call_signature_never_rides_the_openai_wire() {
        let m = Message::new(
            Role::Assistant,
            vec![MessagePart::tool_call_with_signature(
                "call_1",
                "echo",
                serde_json::json!({"msg": "hi"}),
                Some("sig-fc".into()),
            )],
        );
        for replay in [false, true] {
            let vs = convert_message(&m, replay);
            let rendered = vs[0].to_string();
            assert!(
                !rendered.contains("sig-fc"),
                "this wire has no carrier for a call signature, whatever the replay \
                 setting: {rendered}"
            );
        }
    }

    #[test]
    fn reasoning_stays_off_the_wire_when_replay_is_disabled() {
        let m = Message::new(
            Role::Assistant,
            vec![
                MessagePart::Thinking {
                    text: "step 1".into(),
                    signature: Some("c2ln".into()),
                    redacted: None,
                },
                MessagePart::text("the answer"),
            ],
        );
        let vs = convert_message(&m, false);
        assert_eq!(vs.len(), 1);
        assert!(
            vs[0].get("reasoning_content").is_none(),
            "replay off must leave the wire byte-identical to a client that never saw reasoning"
        );
        assert_eq!(vs[0]["content"], "the answer");
    }

    #[test]
    fn an_o_series_usage_only_response_yields_no_thinking_parts() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {"content": "visible answer"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "completion_tokens_details": {"reasoning_tokens": 15}
            }
        });
        let response = OpenAiClient::build_response(&raw).expect("a well-formed body parses");
        assert!(
            !response
                .message
                .parts
                .iter()
                .any(|p| matches!(p, MessagePart::Thinking { .. })),
            "o-series reasoning arrives as usage token counts alone — there is no \
             content to preserve, and none may be invented"
        );
    }

    #[test]
    fn convert_tools_shape() {
        let tools = vec![
            ToolSchema {
                tool: "search".into(),
                description: "Search the web".into(),
                input_schema: serde_json::json!({"type": "object"}),
            },
            ToolSchema {
                tool: "calc".into(),
                description: "Calculate".into(),
                input_schema: serde_json::json!({"type": "object"}),
            },
        ];
        let out = convert_tools(&tools);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0]["function"]["name"], "search");
        assert_eq!(out[1]["function"]["name"], "calc");
    }

    #[test]
    fn input_to_string_passes_through_strings() {
        assert_eq!(input_to_string(&Value::String("raw".into())), "raw");
    }

    #[test]
    fn input_to_string_serializes_objects() {
        let v = serde_json::json!({"a": 1});
        let s = input_to_string(&v);
        assert_eq!(s, r#"{"a":1}"#);
    }

    #[test]
    fn input_to_string_serializes_numbers() {
        let s = input_to_string(&Value::from(42));
        assert_eq!(s, "42");
    }

    #[test]
    fn parse_valid_chunk() {
        let data = r#"{"id":"chatcmpl-1","model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        assert_eq!(chunk.id, "chatcmpl-1");
        assert_eq!(chunk.model, "gpt-4o");
        assert_eq!(chunk.choices.len(), 1);
    }

    #[test]
    fn parse_malformed_returns_none() {
        assert!(OpenAiChunk::parse("not json").is_none());
        assert!(OpenAiChunk::parse("").is_none());
    }

    #[test]
    fn parse_malformed_partial_json_returns_none() {
        // Truncated JSON should also fail gracefully with a warning log.
        assert!(OpenAiChunk::parse(r#"{"id":"chatcmpl-1","choices":[{"delta":{"con"#).is_none());
    }

    #[test]
    fn parse_valid_chunk_with_all_fields() {
        let data = r#"{"id":"abc","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"hello"},"finish_reason":null}],"usage":null}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        assert_eq!(chunk.id, "abc");
        assert_eq!(chunk.model, "gpt-4o");
        assert_eq!(chunk.choices.len(), 1);
        assert!(chunk.usage.is_none());
    }

    #[test]
    fn parse_chunk_missing_usage_defaults_to_none() {
        let data = r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        assert!(chunk.usage.is_none());
    }

    #[test]
    fn parse_final_chunk_with_partial_usage_defaults_missing_fields() {
        let data = r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":15}}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        let usage = chunk.usage.as_ref().expect("usage should parse");
        assert_eq!(usage.prompt_tokens, 15);
        assert_eq!(usage.completion_tokens, 0);
    }

    #[test]
    fn parse_final_chunk_with_usage() {
        let data = r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":42,"completion_tokens":7,"total_tokens":49}}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        assert!(chunk.choices.is_empty());
        let usage = chunk.usage.as_ref().expect("usage");
        assert_eq!(usage.prompt_tokens, 42);
        assert_eq!(usage.completion_tokens, 7);
        let typed: Usage = usage.into();
        assert_eq!(typed.input_tokens, 42);
        assert_eq!(typed.output_tokens, 7);
    }

    #[test]
    fn parse_final_chunk_with_cached_tokens_detail() {
        let data = r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":1024}}}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        let typed: Usage = chunk.usage.as_ref().expect("usage").into();
        assert_eq!(typed.input_tokens, 1200);
        assert_eq!(typed.cached_input_tokens, 1024);
    }

    #[test]
    fn a_generated_counts_sweep_holds_the_openai_subset_invariants() {
        // Deterministic xorshift over the counts' corner space (TESTING
        // doctrine: fixed seed, same cases every run). OpenAI reports
        // cache traffic *inside* `prompt_tokens` — a detail, never a
        // fold — so the invariants are containment and identity: the
        // cached share stays a subset of the parsed input, input and
        // output pass through the conversion unchanged, and any count
        // beyond `u32` saturates to the cap rather than wrapping.
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut oversize_cases = 0usize;
        for _case in 0..48 {
            let prompt = match next() % 4 {
                0 => 0,
                1 => next() % 2_000,
                2 => u64::from(u32::MAX),
                _ => {
                    oversize_cases += 1;
                    u64::from(u32::MAX) + next() % 100_000 + 1
                }
            };
            let cached = if prompt == 0 {
                0
            } else {
                next() % (prompt + 1)
            };
            let completion = match next() % 4 {
                3 => {
                    oversize_cases += 1;
                    u64::from(u32::MAX) + next() % 100_000 + 1
                }
                _ => next() % 1_000,
            };
            // Wire-valid draws: reasoning is a share of the completion,
            // so the generated subset never exceeds it (a saturated
            // completion caps the share at the cap).
            let reasoning_cap = completion.min(u64::from(u32::MAX));
            let reasoning = if reasoning_cap == 0 {
                0
            } else {
                next() % (reasoning_cap + 1)
            };
            let data = serde_json::json!({
                "id": "c1",
                "model": "gpt-4o",
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "prompt_tokens_details": {"cached_tokens": cached},
                    "completion_tokens_details": {"reasoning_tokens": reasoning}
                }
            });
            let chunk = OpenAiChunk::parse(&data.to_string()).unwrap();
            let typed: Usage = chunk.usage.as_ref().expect("usage").into();

            assert!(
                typed.cached_input_tokens <= typed.input_tokens,
                "cached {cached} of prompt {prompt} must stay a subset: {typed:?}"
            );
            assert!(
                typed.reasoning_tokens <= typed.output_tokens,
                "reasoning {reasoning} of completion {completion} must stay a subset: \
                 {typed:?}"
            );
            assert_eq!(
                typed.input_tokens,
                u32::try_from(prompt).unwrap_or(u32::MAX),
                "input passes through the conversion, saturating only at the cap"
            );
            assert_eq!(
                typed.output_tokens,
                u32::try_from(completion).unwrap_or(u32::MAX),
                "output passes through the conversion, saturating only at the cap"
            );
            assert_eq!(
                typed.reasoning_tokens,
                u32::try_from(reasoning).unwrap_or(u32::MAX),
                "reasoning rides as a detail, never folded into the output"
            );
        }
        assert!(
            oversize_cases > 0,
            "anti-vacuity: the sweep really drew above-u32 counts"
        );
    }

    #[test]
    fn a_non_numeric_cached_count_defaults_to_zero_without_dropping_usage() {
        let data = r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":"many"}}}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        let typed: Usage = chunk.usage.as_ref().expect("usage").into();
        assert_eq!(
            typed.input_tokens, 1200,
            "an invalid cached count must not fail the whole usage object"
        );
        assert_eq!(typed.output_tokens, 9);
        assert_eq!(
            typed.cached_input_tokens, 0,
            "a non-numeric cached share parses as zero, never drops the report"
        );
    }

    #[test]
    fn parse_final_chunk_without_cached_tokens_detail_defaults_to_zero() {
        let data = r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":42,"completion_tokens":7}}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        let typed: Usage = chunk.usage.as_ref().expect("usage").into();
        assert_eq!(typed.cached_input_tokens, 0);
    }

    #[test]
    fn parse_final_chunk_with_reasoning_tokens_detail() {
        let data = r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":90,"completion_tokens_details":{"reasoning_tokens":64}}}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        let typed: Usage = chunk.usage.as_ref().expect("usage").into();
        assert_eq!(typed.reasoning_tokens, 64);
        assert_eq!(
            typed.output_tokens, 90,
            "reasoning rides inside the completion count, never added to it"
        );
    }

    #[test]
    fn absent_completion_details_default_to_zero() {
        let data = r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":42,"completion_tokens":7}}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        let typed: Usage = chunk.usage.as_ref().expect("usage").into();
        assert_eq!(typed.reasoning_tokens, 0);
        assert_eq!(typed.cache_write_tokens, 0);
    }

    #[test]
    fn a_non_numeric_reasoning_count_defaults_to_zero_without_dropping_usage() {
        let data = r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":9,"completion_tokens_details":{"reasoning_tokens":"lots"}}}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        let typed: Usage = chunk.usage.as_ref().expect("usage").into();
        assert_eq!(typed.input_tokens, 12);
        assert_eq!(
            typed.reasoning_tokens, 0,
            "a non-numeric reasoning share parses as zero, never drops the report"
        );
    }

    #[test]
    fn non_streaming_usage_reports_reasoning_detail() {
        let raw = serde_json::json!({
            "choices": [
                {"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "completion_tokens_details": {"reasoning_tokens": 25}
            }
        });
        let response = OpenAiClient::build_response(&raw).expect("response parses");
        let usage = response.usage.expect("usage");
        assert_eq!(usage.reasoning_tokens, 25);
        assert_eq!(usage.output_tokens, 40);
    }

    #[test]
    fn openai_totals_compose_without_double_counting() {
        let data = r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":900}}}"#;
        let chunk = OpenAiChunk::parse(data).unwrap();
        let typed: Usage = chunk.usage.as_ref().expect("usage").into();
        assert_eq!(typed.cached_input_tokens, 900);
        assert_eq!(
            typed.input_tokens, 1000,
            "the OpenAI family reports the cached share as a subset of prompt_tokens — the \
             conversation total IS input_tokens; adding the cached share again double-counts"
        );
    }

    #[test]
    fn emitter_usage_and_finish_in_same_chunk() {
        let mut em = StreamEmitter::default();

        let text = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&text);
        em.drain();

        let combined = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":3}}"#,
        )
        .unwrap();
        em.process_chunk(&combined);
        let events = em.drain();

        let delta = events.iter().find_map(|e| match e {
            StreamEvent::MessageDelta(md) => Some(md),
            _ => None,
        });
        let delta = delta.expect("MessageDelta from combined chunk");
        assert_eq!(delta.delta.stop_reason.as_deref(), Some("end_turn"));
        let usage = delta.usage.expect("usage");
        assert_eq!(usage.input_tokens, 8);
        assert_eq!(usage.output_tokens, 3);
    }

    #[test]
    fn emitter_tool_call_stream_with_usage_chunk() {
        let mut em = StreamEmitter::default();

        let open = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"search","arguments":""}}]},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&open);
        em.drain();

        let args = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"q\":\"rust\"}"}}]},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&args);
        em.drain();

        let finish = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"tool_calls"}]}"#,
        )
        .unwrap();
        em.process_chunk(&finish);
        em.drain();

        let usage_chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":50,"completion_tokens":20}}"#,
        )
        .unwrap();
        em.process_chunk(&usage_chunk);
        let events = em.drain();

        let delta = events.iter().find_map(|e| match e {
            StreamEvent::MessageDelta(md) => Some(md),
            _ => None,
        });
        let delta = delta.expect("MessageDelta after usage chunk");
        assert_eq!(delta.delta.stop_reason.as_deref(), Some("tool_call"));
        let usage = delta.usage.expect("usage");
        assert_eq!(usage.input_tokens, 50);
        assert_eq!(usage.output_tokens, 20);
    }

    #[test]
    fn emitter_emits_message_start_on_first_chunk() {
        let mut em = StreamEmitter::default();
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":""},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        let events = em.drain();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::MessageStart(_)))
        );
    }

    #[test]
    fn emitter_text_delta_starts_part_then_deltas() {
        let mut em = StreamEmitter::default();

        // First chunk with text — should emit MessageStart + PartStart + IndexedDelta.
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);

        let events = em.drain();
        assert_eq!(events.len(), 3);
        assert!(matches!(
            events[1],
            StreamEvent::PartStart(ref p) if p.index == TEXT_PART_INDEX
        ));
        assert!(matches!(
            events[2],
            StreamEvent::IndexedDelta(ref d) if d.index == TEXT_PART_INDEX
        ));

        // Second text chunk — should only emit a delta (part already open).
        let chunk2 = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"lo"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk2);
        let events2 = em.drain();
        assert_eq!(events2.len(), 1);
        assert!(matches!(events2[0], StreamEvent::IndexedDelta(_)));
    }

    #[test]
    fn emitter_tool_call_emits_part_start_and_delta() {
        let mut em = StreamEmitter::default();

        // Start message first.
        let chunk0 = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":null},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk0);
        em.drain();

        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_1","function":{"name":"echo","arguments":"{\"msg\":"}}]},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        let events = em.drain();

        assert_eq!(events.len(), 2);
        assert!(matches!(
            events[0],
            StreamEvent::PartStart(ref p) if p.index == 1
        ));
        assert!(matches!(
            events[1],
            StreamEvent::IndexedDelta(ref d) if d.index == 1
        ));
    }

    #[test]
    fn emitter_multi_chunk_tool_call_emits_part_start_once() {
        let mut em = StreamEmitter::default();
        let chunk0 = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":null},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk0);
        em.drain();

        let header = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_1","function":{"name":"echo","arguments":"{\"msg\":"}}]},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&header);
        em.drain();

        let fragment = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"hi\"}"}}]},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&fragment);
        let events = em.drain();
        let deltas: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, StreamEvent::IndexedDelta(_)))
            .collect();
        assert_eq!(
            deltas.len(),
            1,
            "follow-up chunk must emit only an argument delta, not a PartStart"
        );
        assert!(
            events
                .iter()
                .all(|e| !matches!(e, StreamEvent::PartStart(_)))
        );
        assert_eq!(em.open_tool_count, 1);
    }

    #[test]
    fn emitter_multi_chunk_tool_call_accumulates_through_accumulator() {
        use crate::stream::StreamAccumulator;
        let mut em = StreamEmitter::default();
        let mut acc = StreamAccumulator::new();
        let chunks = [
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":null},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_1","function":{"name":"echo","arguments":"{\"msg\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"hi\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"tool_calls"}]}"#,
        ];
        for raw in chunks {
            let chunk = OpenAiChunk::parse(raw).unwrap();
            em.process_chunk(&chunk);
            for ev in em.drain() {
                acc.process(&ev).unwrap();
            }
        }
        for ev in em.finish().unwrap() {
            acc.process(&ev).unwrap();
        }

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 1);
        match &msg.parts[0] {
            MessagePart::ToolCall { name, input, .. } => {
                assert_eq!(name, "echo");
                assert_eq!(input, &serde_json::json!({"msg": "hi"}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn emitter_two_interleaved_multi_chunk_tool_calls_accumulate() {
        use crate::stream::StreamAccumulator;

        let mut em = StreamEmitter::default();
        let mut acc = StreamAccumulator::new();
        let chunks = [
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":null},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"echo","arguments":"{\"msg\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b","function":{"name":"search","arguments":"{\"q\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"b\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"tool_calls"}]}"#,
        ];
        for raw in chunks {
            let chunk = OpenAiChunk::parse(raw).unwrap();
            em.process_chunk(&chunk);
            for ev in em.drain() {
                acc.process(&ev).unwrap();
            }
        }
        for ev in em.finish().unwrap() {
            acc.process(&ev).unwrap();
        }

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 2, "two tool calls expected");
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
    fn text_then_tool_call_stream_preserves_tool_arguments() {
        use crate::stream::StreamAccumulator;

        // The text lane opens at part index 0 and the wire tool index is
        // also 0 — without addressed lane closing and kind-aware routing
        // every InputJson fragment lands in the text slot and the tool
        // executes with `{}`.
        let mut em = StreamEmitter::default();
        let mut acc = StreamAccumulator::new();
        let chunks = [
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"Let me check that."},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"echo","arguments":"{\"msg\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"hi\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"tool_calls"}]}"#,
        ];
        for raw in chunks {
            let chunk = OpenAiChunk::parse(raw).unwrap();
            em.process_chunk(&chunk);
            for ev in em.drain() {
                acc.process(&ev).unwrap();
            }
        }
        for ev in em.finish().unwrap() {
            acc.process(&ev).unwrap();
        }

        let msg = acc.build();
        assert_eq!(
            msg.parts.len(),
            2,
            "the text part and the tool part both flush"
        );
        match &msg.parts[0] {
            MessagePart::Text { text } => assert_eq!(text, "Let me check that."),
            other => panic!("expected Text, got {other:?}"),
        }
        match &msg.parts[1] {
            MessagePart::ToolCall { name, input, .. } => {
                assert_eq!(name, "echo");
                assert_eq!(
                    input,
                    &serde_json::json!({"msg": "hi"}),
                    "the tool arguments must survive the text-lane index collision"
                );
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn tool_call_then_text_reopen_preserves_both() {
        use crate::stream::StreamAccumulator;

        // Wire-legal interleaving: content resumes after tool fragments, so
        // the reopened text lane shares part index 0 with the tool lane.
        let mut em = StreamEmitter::default();
        let mut acc = StreamAccumulator::new();
        let chunks = [
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"echo","arguments":"{\"msg\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"hi\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"Done, here is what I found."},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"tool_calls"}]}"#,
        ];
        for raw in chunks {
            let chunk = OpenAiChunk::parse(raw).unwrap();
            em.process_chunk(&chunk);
            for ev in em.drain() {
                acc.process(&ev).unwrap();
            }
        }
        for ev in em.finish().unwrap() {
            acc.process(&ev).unwrap();
        }

        let msg = acc.build();
        let tool = msg
            .parts
            .iter()
            .find_map(|p| match p {
                MessagePart::ToolCall { name, input, .. } => Some((name.clone(), input.clone())),
                _ => None,
            })
            .expect("the tool call must survive the reopened text lane");
        assert_eq!(tool.0, "echo");
        assert_eq!(tool.1, serde_json::json!({"msg": "hi"}));
        let text = msg
            .parts
            .iter()
            .find_map(|p| match p {
                MessagePart::Text { text } => Some(text.clone()),
                _ => None,
            })
            .expect("the trailing text must survive the reopened lane");
        assert_eq!(text, "Done, here is what I found.");
    }

    #[test]
    fn thinking_then_two_tool_calls_preserve_arguments() {
        use crate::stream::StreamAccumulator;

        // The reasoning lane sits at part index 1 and the second tool
        // call's wire index is also 1 — the collision shape.
        let mut em = StreamEmitter::default();
        let mut acc = StreamAccumulator::new();
        let chunks = [
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"reasoning_content":"thinking hard"},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"echo","arguments":"{\"a\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b","function":{"name":"search","arguments":"{\"q\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"rust\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"tool_calls"}]}"#,
        ];
        for raw in chunks {
            let chunk = OpenAiChunk::parse(raw).unwrap();
            em.process_chunk(&chunk);
            for ev in em.drain() {
                acc.process(&ev).unwrap();
            }
        }
        for ev in em.finish().unwrap() {
            acc.process(&ev).unwrap();
        }

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 3, "thinking plus both tool calls flush");
        match &msg.parts[0] {
            MessagePart::Thinking { text, .. } => {
                assert_eq!(
                    text, "thinking hard",
                    "the reasoning flushes as its own part"
                );
            }
            other => panic!("expected Thinking, got {other:?}"),
        }
        match &msg.parts[1] {
            MessagePart::ToolCall { name, input, .. } => {
                assert_eq!(name, "echo");
                assert_eq!(input, &serde_json::json!({"a": 1}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
        match &msg.parts[2] {
            MessagePart::ToolCall { name, input, .. } => {
                assert_eq!(name, "search");
                assert_eq!(
                    input,
                    &serde_json::json!({"q": "rust"}),
                    "the index-1 call must survive the thinking-lane collision"
                );
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn emitter_real_continuation_chunks_omit_id_and_name() {
        use crate::stream::StreamAccumulator;

        let mut em = StreamEmitter::default();
        let mut acc = StreamAccumulator::new();
        let chunks = [
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":null},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"echo","arguments":"{\"msg\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"hi\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"tool_calls"}]}"#,
        ];
        for raw in chunks {
            let chunk = OpenAiChunk::parse(raw).expect("real chunk shape must deserialize");
            em.process_chunk(&chunk);
            for ev in em.drain() {
                acc.process(&ev).expect("accumulator accepts events");
            }
        }
        for ev in em.finish().expect("clean finish") {
            acc.process(&ev).expect("accumulator accepts finish events");
        }

        let msg = acc.build();
        assert_eq!(msg.parts.len(), 1, "one tool call expected");
        match &msg.parts[0] {
            MessagePart::ToolCall { name, input, .. } => {
                assert_eq!(name, "echo");
                assert_eq!(
                    input,
                    &serde_json::json!({"msg": "hi"}),
                    "continuation fragment must accumulate, not be dropped"
                );
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn tool_open_closes_text_lane_with_addressed_stop() {
        let mut em = StreamEmitter::default();
        let text = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"let me look"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&text);
        em.drain();

        let tool = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"echo","arguments":"{}"}}]},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&tool);
        let events = em.drain();

        assert!(
            matches!(
                events.first(),
                Some(StreamEvent::PartStop { index: Some(0) })
            ),
            "the open text lane must close with an addressed stop before the tool part opens: {events:?}"
        );
        assert!(
            matches!(events.get(1), Some(StreamEvent::PartStart(ps))
                if matches!(ps.part, Some(MessagePart::ToolCall { .. }))),
            "the tool PartStart follows the lane close: {events:?}"
        );
    }

    #[test]
    fn tool_open_closes_thinking_lane_with_addressed_stop() {
        let mut em = StreamEmitter::default();
        let reasoning = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"reasoning_content":"deliberating"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&reasoning);
        em.drain();

        let tool = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b","function":{"name":"search","arguments":"{}"}}]},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&tool);
        let events = em.drain();

        assert!(
            matches!(
                events.first(),
                Some(StreamEvent::PartStop { index: Some(1) })
            ),
            "the open thinking lane must close with an addressed stop naming part index 1 \
             before a tool call at the same wire index opens: {events:?}"
        );
        assert!(
            matches!(events.get(1), Some(StreamEvent::PartStart(ps))
                if matches!(ps.part, Some(MessagePart::ToolCall { .. }))),
            "the tool PartStart follows the lane close: {events:?}"
        );
    }

    #[test]
    fn emitter_finish_emits_part_stops_and_message_delta() {
        let mut em = StreamEmitter::default();

        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        em.drain();

        let finish = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"stop"}]}"#,
        )
        .unwrap();
        em.process_chunk(&finish);
        let part_stop_events = em.drain();
        assert_eq!(part_stop_events.len(), 1);
        assert!(matches!(part_stop_events[0], StreamEvent::PartStop { .. }));

        let events = em.finish().unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::MessageDelta(_)))
        );
    }

    #[test]
    fn emitter_finish_closes_lanes_so_late_delta_reopens() {
        let mut em = StreamEmitter::default();

        let text_chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&text_chunk);
        em.drain();

        let finish = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"stop"}]}"#,
        )
        .unwrap();
        em.process_chunk(&finish);
        em.drain();
        assert!(
            matches!(em.text, PartLane::Closed),
            "process_finish must close the text lane"
        );

        let late_delta = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"more"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&late_delta);
        let events = em.drain();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::PartStart(_))),
            "a delta after finish must re-open the text lane with PartStart"
        );
    }

    #[test]
    fn emitter_finish_with_tool_calls_stop_reason() {
        let mut em = StreamEmitter::default();

        let chunk0 = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk0);
        em.drain();

        let tool_chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"echo","arguments":""}}]},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&tool_chunk);
        em.drain();

        let finish = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"tool_calls"}]}"#,
        )
        .unwrap();
        em.process_chunk(&finish);
        let part_stop_events = em.drain();
        assert_eq!(part_stop_events.len(), 1);
        assert!(matches!(part_stop_events[0], StreamEvent::PartStop { .. }));

        let events = em.finish().unwrap();
        let delta = events.iter().find_map(|e| match e {
            StreamEvent::MessageDelta(md) => Some(md),
            _ => None,
        });
        let delta = delta.expect("MessageDelta");
        assert_eq!(delta.delta.stop_reason.as_deref(), Some("tool_call"));
    }

    #[test]
    fn emitter_finish_appends_message_stop() {
        let mut em = StreamEmitter::default();
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        em.drain();

        let finish = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"stop"}]}"#,
        )
        .unwrap();
        em.process_chunk(&finish);
        em.drain();

        let final_events = em.finish().unwrap();
        assert!(matches!(
            final_events.last(),
            Some(StreamEvent::MessageStop)
        ));
    }

    #[test]
    fn emitter_finish_without_start_is_empty() {
        let mut em = StreamEmitter::default();
        let events = em.finish().unwrap();
        assert!(events.is_empty());
    }

    #[test]
    fn midstream_error_payload_is_recognized_and_classified() {
        let payload = r#"{"error":{"message":"Rate limit reached","type":"rate_limit_error","code":"rate_limit_exceeded"}}"#;
        let parsed = OpenAiStreamError::parse(payload)
            .expect("an error object payload must parse as a mid-stream error");
        assert!(
            matches!(parsed.classify(), ApiError::RateLimit { .. }),
            "a rate_limit_error payload must classify as RateLimit"
        );

        let server_error = r#"{"error":{"message":"upstream melted","type":"server_error"}}"#;
        let parsed = OpenAiStreamError::parse(server_error)
            .expect("an error object payload must parse as a mid-stream error");
        let err = parsed.classify();
        assert!(
            !matches!(err, ApiError::RateLimit { .. }),
            "non-rate-limit payloads stay provider errors"
        );
        assert!(
            err.to_string().contains("server_error"),
            "the error must name the provider's type: {err}"
        );

        let overloaded = OpenAiStreamError::parse(
            r#"{"error":{"message":"upstream overloaded","type":"server_error","code":503}}"#,
        )
        .unwrap();
        let err = overloaded.classify();
        assert!(
            matches!(&err, ApiError::RateLimit { message, .. } if message.contains("503")),
            "a 503 error chunk must classify as RateLimit with the status in the \
             detail so downstream overload detection reads Overloaded: {err}"
        );
    }

    #[test]
    fn malformed_non_error_payloads_are_still_skipped() {
        assert!(
            OpenAiStreamError::parse(r#"{"id":123}"#).is_none(),
            "a chunk-shaped payload that merely failed strict parsing must stay a skip"
        );
        assert!(
            OpenAiStreamError::parse("not json").is_none(),
            "garbage must stay a skip"
        );
        assert!(
            OpenAiStreamError::parse(r#"{"error":{"message":"x","object":"error"}}"#).is_some(),
            "an error object with sibling fields inside it must still parse"
        );
        let string_shaped = OpenAiStreamError::parse(r#"{"error":"internal server error"}"#)
            .expect("a bare string error payload must parse as a mid-stream error");
        assert_eq!(string_shaped.message, "internal server error");
        assert!(
            !matches!(string_shaped.classify(), ApiError::RateLimit { .. }),
            "a string error carries no class and stays a provider error"
        );
    }

    #[test]
    fn midstream_error_chunk_surfaces_as_an_error() {
        let mut em = StreamEmitter::default();
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"par"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        em.drain();

        let err_payload = OpenAiStreamError::parse(
            r#"{"error":{"message":"server overloaded","type":"server_error"}}"#,
        )
        .unwrap();
        em.record_error(&err_payload);
        let drained = em.drain();
        assert!(
            drained
                .iter()
                .all(|e| !matches!(e, StreamEvent::MessageStop)),
            "no clean MessageStop may be emitted alongside the failure: {drained:?}"
        );
        let err = em
            .finish()
            .expect_err("finish must surface the recorded error");
        assert!(
            err.to_string().contains("server overloaded"),
            "the terminal error must carry the provider's message: {err}"
        );
    }

    #[test]
    fn emitter_finish_reason_length_maps_to_max_tokens() {
        let mut em = StreamEmitter::default();
        let chunk0 = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"x"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk0);
        em.drain();

        let finish = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"length"}]}"#,
        )
        .unwrap();
        em.process_chunk(&finish);
        em.drain();

        let events = em.finish().unwrap();
        let delta = events.iter().find_map(|e| match e {
            StreamEvent::MessageDelta(md) => Some(md),
            _ => None,
        });
        let delta = delta.expect("MessageDelta");
        assert_eq!(delta.delta.stop_reason.as_deref(), Some("max_tokens"));
    }

    #[test]
    fn emitter_empty_content_does_not_open_text_part() {
        let mut em = StreamEmitter::default();
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":""},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        let events = em.drain();

        // Only MessageStart, no PartStart for empty content.
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], StreamEvent::MessageStart(_)));
    }

    #[test]
    fn emitter_double_finish_ignored() {
        let mut em = StreamEmitter::default();
        let chunk0 = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk0);
        em.drain();

        let finish1 = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"stop"}]}"#,
        )
        .unwrap();
        em.process_chunk(&finish1);
        em.drain();

        // Second finish should not emit anything extra.
        let finish2 = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":null,"finish_reason":"stop"}]}"#,
        )
        .unwrap();
        em.process_chunk(&finish2);
        let events = em.drain();
        assert!(events.is_empty());
    }

    #[test]
    fn sse_reader_take_line_extracts_newline_terminated() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: "data: hello\n".into(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let line = reader.take_line().unwrap().unwrap();
        assert_eq!(line, "data: hello");
        assert!(reader.buf.is_empty());
    }

    #[test]
    fn sse_reader_take_line_returns_none_without_newline() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: "partial".into(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        assert!(reader.take_line().unwrap().is_none());
    }

    #[test]
    fn sse_reader_take_line_handles_multiple_lines() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: "line1\nline2\n".into(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        assert_eq!(reader.take_line().unwrap().unwrap(), "line1");
        assert_eq!(reader.take_line().unwrap().unwrap(), "line2");
    }

    #[test]
    fn sse_reader_take_line_trims_cr() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: "data: hi\r\n".into(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let line = reader.take_line().unwrap().unwrap();
        assert_eq!(line, "data: hi");
    }

    #[test]
    fn builder_timeouts_applied_on_build() {
        let client = OpenAiClient::builder()
            .with_api_key("sk-test")
            .with_timeout(Duration::from_mins(3))
            .with_connect_timeout(Duration::from_secs(15))
            .build();
        assert!(client.is_ok(), "build should succeed with valid timeouts");
    }

    #[tokio::test]
    async fn sse_reader_take_line_splits_on_newline() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: "data: hello\ndata: world\n".to_string().into_bytes(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        assert_eq!(reader.take_line().unwrap(), Some("data: hello".to_string()));
        assert_eq!(reader.take_line().unwrap(), Some("data: world".to_string()));
        assert_eq!(reader.take_line().unwrap(), None);
    }

    #[tokio::test]
    async fn sse_reader_next_data_extracts_payload() {
        let data = "data: {\"id\":\"c1\",\"model\":\"gpt-4o\",\"choices\":[]}\n\n";
        let stream = futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>(data.to_string().into())]);
        let mut reader = SseReader {
            bytes: Box::pin(stream),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let result = reader.next_openai_data().await.unwrap();
        assert!(result.is_some());
        assert!(result.unwrap().contains("c1"));
    }

    #[tokio::test]
    async fn sse_reader_streams_a_recording_handed_over_as_one_chunk() {
        let record = |n: usize| {
            format!(
                "data: {{\"id\":\"chatcmpl-1\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"token {n}\"}}}}]}}\n\n"
            )
        };
        let records = 20_000;
        let mut body = Vec::new();
        for n in 0..records {
            body.extend_from_slice(record(n).as_bytes());
        }
        body.extend_from_slice(b"data: [DONE]\n\n");
        assert!(
            body.len() > 1_048_576,
            "the recording outsizes the reader's 1 MiB bound: {} bytes",
            body.len()
        );
        let mut reader = SseReader::new(crate::transport::TransportResponse::from_bytes(
            200,
            Vec::new(),
            body,
        ));

        let mut deltas = 0_usize;
        while let Some(data) = reader
            .next_openai_data()
            .await
            .expect("no line of the recording crosses the bound")
        {
            assert!(data.contains("token "), "every record is a delta: {data}");
            deltas = deltas.saturating_add(1);
        }
        assert_eq!(deltas, records, "every delta record was consumed");
        assert!(
            reader.done_marker_seen(),
            "the sentinel ended the stream, not a cut connection"
        );
    }

    #[tokio::test]
    async fn sse_reader_next_data_done_returns_none() {
        let stream =
            futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>("data: [DONE]\n\n".into())]);
        let mut reader = SseReader {
            bytes: Box::pin(stream),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let result = reader.next_openai_data().await.unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn sse_reader_buffer_overflow_returns_error() {
        let huge = "x".repeat(2 * 1024 * 1024);
        let stream = futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>(huge.into())]);
        let mut reader = super::SseReader {
            bytes: Box::pin(stream),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let result = reader.next_openai_data().await;
        assert!(result.is_err(), "should error on buffer overflow");
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("SSE buffer"),
            "error should mention SSE buffer: {err_msg}"
        );
    }

    #[test]
    fn max_response_body_is_ten_mb() {
        assert_eq!(super::super::MAX_RESPONSE_BODY, 10 * 1024 * 1024);
    }

    #[test]
    fn request_body_response_format_emitted() {
        let msgs = vec![Message::user("hi")];
        let rf =
            crate::structured::ResponseFormat::new("action", serde_json::json!({"type": "object"}));
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            Some(&rf),
            &ToolConstraint::None,
            false,
        );
        let json = body.to_json(false);

        assert_eq!(json["response_format"]["type"], "json_schema");
        assert_eq!(json["response_format"]["json_schema"]["name"], "action");
        assert_eq!(
            json["response_format"]["json_schema"]["schema"],
            serde_json::json!({"type": "object"})
        );
        assert_eq!(json["response_format"]["json_schema"]["strict"], true);
    }

    #[test]
    fn request_body_response_format_absent_when_none() {
        let msgs = vec![Message::user("hi")];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        );
        let json = body.to_json(false);
        assert!(
            json.get("response_format").is_none(),
            "response_format should be absent (not null) when not set"
        );
    }

    #[test]
    fn request_body_response_format_suppresses_tools() {
        let msgs = vec![Message::user("hi")];
        let caller_tool = ToolSchema {
            tool: "read".into(),
            description: "Read".into(),
            input_schema: serde_json::json!({"type": "object"}),
        };
        let rf =
            crate::structured::ResponseFormat::new("result", serde_json::json!({"type": "object"}));
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            Some(&[caller_tool]),
            Some(&rf),
            &ToolConstraint::None,
            false,
        );
        let json = body.to_json(false);

        assert!(
            json.get("tools").is_none(),
            "tools key should be absent when response_format is set"
        );
        assert!(json.get("response_format").is_some());
    }

    #[test]
    fn extract_structured_from_text_part() {
        let client = OpenAiClient::builder()
            .with_api_key("test")
            .build()
            .unwrap();
        let message = Message::assistant(r#"{"tool": "write", "args": {}}"#);
        let value = client.extract_structured(&message);
        assert_eq!(value["tool"], "write");
    }

    #[test]
    fn extract_structured_from_tool_call_part() {
        let client = OpenAiClient::builder()
            .with_api_key("test")
            .build()
            .unwrap();
        let message = Message::new(
            Role::Assistant,
            vec![MessagePart::tool_call(
                "tc_1",
                "action",
                serde_json::json!({"tool": "read", "args": {}}),
            )],
        );
        let value = client.extract_structured(&message);
        assert_eq!(value["tool"], "read");
    }

    #[test]
    fn extract_structured_prose_falls_back_to_string() {
        let client = OpenAiClient::builder()
            .with_api_key("test")
            .build()
            .unwrap();
        let message = Message::assistant("I cannot produce that.");
        let value = client.extract_structured(&message);
        assert_eq!(value, serde_json::json!("I cannot produce that."));
    }

    #[test]
    fn build_response_captures_reasoning_content_as_a_thinking_part() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "visible answer",
                    "reasoning_content": "internal reasoning"
                },
                "finish_reason": "stop"
            }]
        });
        let response = OpenAiClient::build_response(&raw).expect("a well-formed body parses");
        assert_eq!(
            response.message.parts.len(),
            2,
            "reasoning and visible text flush as two parts, reasoning first: {:?}",
            response.message.parts
        );
        assert!(
            matches!(
                response.message.parts.first(),
                Some(MessagePart::Thinking { text, signature, redacted })
                    if text == "internal reasoning"
                        && signature.is_none()
                        && redacted.is_none()
            ),
            "the non-streaming reader captures reasoning_content as a thinking part: {:?}",
            response.message.parts
        );
        assert_eq!(
            response.message.text_content(),
            "visible answer",
            "the visible text still arrives as the message's text content"
        );
    }

    #[test]
    fn build_response_maps_text_and_stop_finish_reason() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {"content": "hello"},
                "finish_reason": "stop"
            }]
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        assert_eq!(response.message.role, Role::Assistant);
        assert_eq!(response.message.text_content(), "hello");
        assert_eq!(response.stop_reason, StreamStopReason::EndTurn);
    }

    #[test]
    fn build_response_maps_tool_calls_finish_reason() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {"name": "search", "arguments": "{\"q\": \"x\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        assert_eq!(response.message.parts.len(), 1);
        match &response.message.parts[0] {
            MessagePart::ToolCall {
                id, name, input, ..
            } => {
                assert_eq!(id, "call_1");
                assert_eq!(name, "search");
                assert_eq!(input, &serde_json::json!({"q": "x"}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
        assert_eq!(response.stop_reason, StreamStopReason::ToolCall);
    }

    #[test]
    fn build_response_maps_length_to_max_tokens() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {"content": "truncated"},
                "finish_reason": "length"
            }]
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        assert_eq!(response.stop_reason, StreamStopReason::MaxTokens);
    }

    #[test]
    fn build_response_extracts_usage() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {"content": "hi"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 42, "completion_tokens": 7}
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        assert_eq!(response.usage.expect("usage").input_tokens, 42);
        assert_eq!(response.usage.expect("usage").output_tokens, 7);
        assert_eq!(response.usage.expect("usage").total_tokens(), 49);
    }

    #[test]
    fn build_response_missing_usage_is_none() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {"content": "hi"},
                "finish_reason": "stop"
            }]
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        assert!(response.usage.is_none());
    }

    #[test]
    fn build_response_zero_usage_collapses_to_none() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {"content": "hi"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0}
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        assert!(
            response.usage.is_none(),
            "all-zero usage must collapse to None"
        );
    }

    #[test]
    fn build_response_text_and_tool_calls_combined() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "Let me search",
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {"name": "search", "arguments": "{\"q\": \"x\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        assert_eq!(response.message.parts.len(), 2);
        assert!(response.message.parts[0].is_text());
        assert!(response.message.parts[1].is_tool_call());
        assert_eq!(response.stop_reason, StreamStopReason::ToolCall);
    }

    #[test]
    fn build_response_multiple_tool_calls_preserve_order() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [
                        {"id": "a", "function": {"name": "first", "arguments": "{}"}},
                        {"id": "b", "function": {"name": "second", "arguments": "{\"n\": 2}"}}
                    ]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        assert_eq!(response.message.parts.len(), 2);
        match &response.message.parts[0] {
            MessagePart::ToolCall { id, name, .. } => {
                assert_eq!(id, "a");
                assert_eq!(name, "first");
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
        match &response.message.parts[1] {
            MessagePart::ToolCall { id, name, .. } => {
                assert_eq!(id, "b");
                assert_eq!(name, "second");
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn build_response_malformed_arguments_returns_error() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {"name": "search", "arguments": "not valid json{"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let result = OpenAiClient::build_response(&raw);
        assert!(
            result.is_err(),
            "malformed non-empty arguments must surface as an error, not silently default to {{}}"
        );
    }

    #[test]
    fn build_response_empty_arguments_defaults_to_empty_object() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {"name": "search", "arguments": ""}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        match &response.message.parts[0] {
            MessagePart::ToolCall { input, .. } => {
                assert_eq!(input, &serde_json::json!({}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn build_response_missing_arguments_defaults_to_empty_object() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {"name": "search"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        match &response.message.parts[0] {
            MessagePart::ToolCall { input, .. } => {
                assert_eq!(input, &serde_json::json!({}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn build_response_missing_choices_yields_empty_message() {
        let raw = serde_json::json!({});
        let response = OpenAiClient::build_response(&raw).unwrap();
        assert!(response.message.parts.is_empty());
        assert_eq!(response.stop_reason, StreamStopReason::EndTurn);
    }

    #[test]
    fn build_response_unrecognized_finish_reason_defaults_to_end_turn() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {"content": "hi"},
                "finish_reason": "content_filter"
            }]
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        assert_eq!(response.stop_reason, StreamStopReason::EndTurn);
    }

    #[test]
    fn openai_strict_sets_flag_and_tightens() {
        let msgs = vec![Message::user("hi")];
        let tools = vec![ToolSchema {
            tool: "echo".into(),
            description: "Echo".into(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"msg": {"type": "string"}}
            }),
        }];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            Some(&tools),
            None,
            &ToolConstraint::Strict,
            false,
        );
        let json = body.to_json(false);

        let tools_arr = json["tools"].as_array().unwrap();
        assert_eq!(tools_arr.len(), 1);
        assert_eq!(tools_arr[0]["function"]["strict"], true);
        // Schema tightened: additionalProperties false, required enumerated.
        let params = &tools_arr[0]["function"]["parameters"];
        assert_eq!(params["additionalProperties"], false);
        let required = params["required"].as_array().unwrap();
        assert_eq!(required.len(), 1);
        assert_eq!(required[0], "msg");
    }

    #[test]
    fn openai_none_constraint_unchanged_shape() {
        // Default None must produce a plain body: no `strict` field, no
        // tightening, no guided_json.
        let msgs = vec![Message::user("hi")];
        let tools = vec![ToolSchema {
            tool: "echo".into(),
            description: "Echo".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }];
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            Some(&tools),
            None,
            &ToolConstraint::None,
            false,
        );
        let json = body.to_json(false);

        let tools_arr = json["tools"].as_array().unwrap();
        // No `strict` field on the function entry under None.
        assert!(
            tools_arr[0]["function"].get("strict").is_none(),
            "strict must not appear under ToolConstraint::None"
        );
        assert!(
            json.get("guided_json").is_none(),
            "guided_json must not appear under ToolConstraint::None"
        );
        // input_schema is passed through unchanged (no tightening).
        assert_eq!(
            tools_arr[0]["function"]["parameters"],
            serde_json::json!({"type": "object"})
        );
    }

    #[test]
    fn openai_strict_suppressed_when_response_format_set() {
        // With both set, tools is absent and no strict emission happens.
        let msgs = vec![Message::user("hi")];
        let caller_tool = ToolSchema {
            tool: "read".into(),
            description: "Read".into(),
            input_schema: serde_json::json!({"type": "object"}),
        };
        let rf =
            crate::structured::ResponseFormat::new("result", serde_json::json!({"type": "object"}));
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            Some(&[caller_tool]),
            Some(&rf),
            &ToolConstraint::Strict,
            false,
        );
        let json = body.to_json(false);

        assert!(
            json.get("tools").is_none(),
            "tools must be absent when response_format is set"
        );
        assert!(
            json.get("guided_json").is_none(),
            "guided_json must be absent when response_format is set"
        );
        assert!(json.get("response_format").is_some());
    }

    #[cfg(feature = "grammar")]
    #[test]
    fn openai_grammar_injects_guided_json() {
        use crate::provider::grammar::JsonSchemaGrammar;
        use crate::structured::ToolConstraint;

        let msgs = vec![Message::user("hi")];
        let tools = vec![ToolSchema {
            tool: "echo".into(),
            description: "Echo".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }];
        let grammar = std::sync::Arc::new(
            JsonSchemaGrammar::from_schemas(&tools).expect("well-formed test schemas compile"),
        );
        let constraint = ToolConstraint::Grammar(grammar);
        let body = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            Some(&tools),
            None,
            &constraint,
            false,
        );
        let json = body.to_json(false);

        // guided_json carries the compiled grammar string.
        let guided = json["guided_json"].as_str().unwrap();
        assert!(
            guided.contains("echo"),
            "guided_json should reference the tool: {guided}"
        );
        // Tools are still advertised (Grammar is about the sampler, not
        // tool visibility).
        assert!(json.get("tools").is_some());
        // Under Grammar, no `strict: true` is emitted (that's Strict's path).
        let tools_arr = json["tools"].as_array().unwrap();
        assert!(tools_arr[0]["function"].get("strict").is_none());
    }

    #[cfg(feature = "grammar")]
    #[test]
    fn openai_grammar_without_tools_omits_guided_json() {
        use crate::provider::grammar::JsonSchemaGrammar;
        use crate::structured::ToolConstraint;

        let msgs = vec![Message::user("hi")];
        let grammar = std::sync::Arc::new(
            JsonSchemaGrammar::from_schemas(&[]).expect("an empty slice compiles"),
        );
        let constraint = ToolConstraint::Grammar(grammar);

        // No tools registered: guided_json must be absent so the model's
        // free-text output is not forced into the (empty) tool grammar.
        let body = RequestBody::build("gpt-4o", &msgs, None, None, None, &constraint, false);
        let json = body.to_json(false);
        assert!(
            json.get("guided_json").is_none(),
            "guided_json must be absent when no tools are registered"
        );
        assert!(
            json.get("tools").is_none(),
            "tools must be absent when none were supplied"
        );

        // Empty tool slice: same outcome — no guided_json, no tools.
        let body = RequestBody::build("gpt-4o", &msgs, None, Some(&[]), None, &constraint, false);
        let json = body.to_json(false);
        assert!(
            json.get("guided_json").is_none(),
            "guided_json must be absent for an empty tool slice"
        );
    }

    #[test]
    fn convert_message_system_role_emitted_inline() {
        // OpenAI accepts an inline {role: "system"} message natively, so a
        // Role::System message is emitted verbatim (not folded into a
        // top-level field).
        let msg = Message::new(Role::System, vec![MessagePart::text("stay on task")]);
        let value = convert_message(&msg, false).remove(0);
        assert_eq!(value["role"], "system");
        assert_eq!(value["content"], "stay on task");
    }

    #[test]
    fn openai_delta_reasoning_content_emits_thinking() {
        let mut em = StreamEmitter::default();
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"o1","choices":[{"delta":{"reasoning_content":"thinking…"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        let events = em.drain();

        // Expect at least one IndexedDelta carrying Thinking.
        let thinking = events.iter().find_map(|e| match e {
            StreamEvent::IndexedDelta(d) => match &d.delta {
                DeltaPart::Thinking { text, .. } => Some(text.clone()),
                _ => None,
            },
            _ => None,
        });
        assert_eq!(thinking.as_deref(), Some("thinking…"));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::PartStart(_))),
            "a PartStart should fire for the reasoning lane"
        );
    }

    #[test]
    fn openai_delta_reasoning_alias_works() {
        let mut em = StreamEmitter::default();
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"o1","choices":[{"delta":{"reasoning":"via alias"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        let events = em.drain();

        let thinking = events.iter().find_map(|e| match e {
            StreamEvent::IndexedDelta(d) => match &d.delta {
                DeltaPart::Thinking { text, .. } => Some(text.clone()),
                _ => None,
            },
            _ => None,
        });
        assert_eq!(
            thinking.as_deref(),
            Some("via alias"),
            "#[serde(alias = \"reasoning\")] must accept the field"
        );
    }

    #[test]
    fn openai_reasoning_does_not_open_text_part() {
        let mut em = StreamEmitter::default();
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"o1","choices":[{"delta":{"reasoning_content":"reasoning only"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        let events = em.drain();

        // No Text delta should be emitted from a reasoning-only chunk.
        let has_text = events.iter().any(|e| {
            matches!(
                e,
                StreamEvent::IndexedDelta(d) if matches!(d.delta, DeltaPart::Text { .. })
            )
        });
        assert!(!has_text, "reasoning-only chunk must not emit Text deltas");
        assert!(
            matches!(em.text, PartLane::Closed),
            "reasoning must not open the text lane"
        );
    }

    #[test]
    fn openai_reasoning_and_text_interleave() {
        let mut em = StreamEmitter::default();

        // Chunk 1: reasoning.
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"o1","choices":[{"delta":{"reasoning_content":"think"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);

        // Chunk 2: text.
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"o1","choices":[{"delta":{"content":"answer"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        let events = em.drain();

        // Both lanes should have fired — one Thinking, one Text.
        let has_thinking = events.iter().any(|e| {
            matches!(
                e,
                StreamEvent::IndexedDelta(d) if matches!(d.delta, DeltaPart::Thinking { .. })
            )
        });
        let has_text = events.iter().any(|e| {
            matches!(
                e,
                StreamEvent::IndexedDelta(d) if matches!(d.delta, DeltaPart::Text { .. })
            )
        });
        assert!(has_thinking, "a Thinking delta should have fired");
        assert!(has_text, "a Text delta should have fired");

        // The lane switch from reasoning to text must emit exactly one
        // PartStop for the reasoning lane before the text PartStart, so at
        // most one content lane is ever open.
        let lane_switch_stops = events
            .iter()
            .filter(|e| matches!(e, StreamEvent::PartStop { .. }))
            .count();
        assert_eq!(
            lane_switch_stops, 1,
            "lane switch must close the reasoning lane with one PartStop"
        );
    }

    #[test]
    fn openai_combined_content_and_reasoning_in_one_delta() {
        // A single delta object can carry both content and reasoning_content.
        // The reasoning lane processes first — a close tag inside the same
        // delta must emit its thinking before any content the delta also
        // carries, matching the non-streaming assembly — then the content
        // opens the text lane. Lock in the expected sequence:
        // PartStart(thinking) → ThinkingDelta → PartStop → PartStart(text) →
        // TextDelta.
        let mut em = StreamEmitter::default();
        let chunk = OpenAiChunk::parse(
            r#"{"id":"c1","model":"o1","choices":[{"delta":{"content":"answer","reasoning_content":"why"},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&chunk);
        let events = em.drain();

        let has_text = events.iter().any(|e| {
            matches!(
                e,
                StreamEvent::IndexedDelta(d) if matches!(d.delta, DeltaPart::Text { ref text } if text == "answer")
            )
        });
        let has_thinking = events.iter().any(|e| {
            matches!(
                e,
                StreamEvent::IndexedDelta(d) if matches!(d.delta, DeltaPart::Thinking { ref text, .. } if text == "why")
            )
        });
        assert!(has_text, "text delta must fire");
        assert!(has_thinking, "thinking delta must fire");

        // The text lane opens after the reasoning lane, so the reasoning
        // lane must be closed with exactly one PartStop between them.
        let stops = events
            .iter()
            .filter(|e| matches!(e, StreamEvent::PartStop { .. }))
            .count();
        assert_eq!(stops, 1, "exactly one PartStop for the reasoning lane");

        // Ordering: ThinkingDelta → PartStop → TextDelta.
        let text_idx = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    StreamEvent::IndexedDelta(d) if matches!(d.delta, DeltaPart::Text { .. })
                )
            })
            .expect("text delta present");
        let stop_idx = events
            .iter()
            .position(|e| matches!(e, StreamEvent::PartStop { .. }))
            .expect("PartStop present");
        let thinking_idx = events
            .iter()
            .rposition(|e| {
                matches!(
                    e,
                    StreamEvent::IndexedDelta(d) if matches!(d.delta, DeltaPart::Thinking { .. })
                )
            })
            .expect("thinking delta present");
        assert!(
            thinking_idx < stop_idx,
            "thinking delta before the PartStop that closes its lane"
        );
        assert!(
            stop_idx < text_idx,
            "PartStop before the text delta of the same shared chunk"
        );
    }

    #[test]
    fn request_body_omits_tools_for_empty_slice() {
        let body = RequestBody::build(
            "m",
            &[crate::message::Message::user("hi")],
            None,
            Some(&[]),
            None,
            &ToolConstraint::None,
            false,
        )
        .to_json(false);
        assert!(
            body.get("tools").is_none(),
            "an empty tool list must be omitted, not sent as []; got {}",
            body.get("tools").unwrap_or(&serde_json::Value::Null)
        );
    }

    #[test]
    fn completions_url_has_no_double_slash_for_trailing_slash_base() {
        let bare = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url("https://api.example.com/v1")
            .build()
            .expect("client builds");
        let slashed = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url("https://api.example.com/v1/")
            .build()
            .expect("client builds");
        assert_eq!(
            slashed.completions_url(),
            bare.completions_url(),
            "a trailing-slash base URL must join to the same request URL as the bare one"
        );
    }

    #[test]
    fn convert_message_keeps_text_alongside_tool_results() {
        let msg = crate::message::Message::new(
            crate::message::Role::User,
            vec![
                crate::message::MessagePart::text("stale results, search again"),
                crate::message::MessagePart::tool_result(
                    "c1",
                    "search",
                    crate::message::ToolContent::from_string("[]"),
                    false,
                ),
            ],
        );
        let json = serde_json::to_string(&convert_message(&msg, false)).unwrap_or_default();
        assert!(
            json.contains("stale results, search again"),
            "text parts accompanying tool results must reach the model; got {json}"
        );
        let messages = convert_message(&msg, false);
        assert_eq!(
            messages.len(),
            2,
            "one tool message plus the trailing user text message: {messages:?}"
        );
        assert_eq!(messages[0]["role"], "tool", "the tool result comes first");
        assert_eq!(messages[0]["tool_call_id"], "c1");
        assert_eq!(
            messages[1]["role"], "user",
            "the preserved text rides as a trailing user message"
        );
        assert_eq!(messages[1]["content"], "stale results, search again");
    }

    async fn captured_effort_body(
        default: Option<crate::structured::ThinkingEffort>,
        options: crate::structured::RequestOptions,
    ) -> String {
        use futures::StreamExt;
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

        let mut builder = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}"));
        if let Some(effort) = default {
            builder = builder.thinking_effort(effort);
        }
        let client = builder.build().unwrap();
        let mut stream =
            client.stream_messages_with_options(&crate::api::StreamRequest::new(vec![]), options);
        let _ = stream.next().await;
        server.await.unwrap()
    }

    #[tokio::test]
    async fn a_client_effort_default_is_overridden_per_request() {
        let default_alone = captured_effort_body(
            Some(crate::structured::ThinkingEffort::Medium),
            crate::structured::RequestOptions::new(),
        )
        .await;
        assert!(
            default_alone.contains("\"reasoning_effort\":\"medium\""),
            "an unset per-request effort leaves the client default on the wire: {default_alone}"
        );
        let overridden = captured_effort_body(
            Some(crate::structured::ThinkingEffort::Medium),
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::High),
        )
        .await;
        assert!(
            overridden.contains("\"reasoning_effort\":\"high\"")
                && !overridden.contains("\"medium\""),
            "the per-request effort wins over the client default: {overridden}"
        );
        let no_default = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::High),
        )
        .await;
        assert!(
            no_default.contains("\"reasoning_effort\":\"high\""),
            "a request effort reaches the wire without any client default: {no_default}"
        );
    }

    /// An assistant message whose history carries one thinking part per
    /// entry plus a trailing text part.
    fn assistant_with_thinking(traces: &[&str]) -> crate::message::Message {
        let mut parts: Vec<crate::message::MessagePart> = traces
            .iter()
            .map(|text| crate::message::MessagePart::Thinking {
                text: (*text).to_string(),
                signature: None,
                redacted: None,
            })
            .collect();
        parts.push(crate::message::MessagePart::text("the answer"));
        crate::message::Message::new(crate::message::Role::Assistant, parts)
    }

    /// Capture the streaming body a client puts on the wire for one
    /// history, with replay on or off.
    async fn captured_replay_body(replay: bool, history: Vec<crate::message::Message>) -> String {
        use futures::StreamExt;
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

        let mut builder = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}"));
        if replay {
            builder = builder.replay_reasoning(true);
        }
        let client = builder.build().unwrap();
        let mut stream = client.stream_messages_with_options(
            &crate::api::StreamRequest::new(history),
            crate::structured::RequestOptions::default(),
        );
        let _ = stream.next().await;
        server.await.unwrap()
    }

    #[tokio::test]
    async fn replayed_reasoning_rides_the_wire_only_when_enabled() {
        let on =
            captured_replay_body(true, vec![assistant_with_thinking(&["first dedup pass"])]).await;
        assert!(
            on.contains("\"reasoning_content\":\"first dedup pass\""),
            "an enabled client replays history thinking as the assistant's reasoning_content: {on}"
        );
        let off =
            captured_replay_body(false, vec![assistant_with_thinking(&["first dedup pass"])]).await;
        assert!(
            !off.contains("reasoning_content"),
            "off by default — requests stay byte-identical to a client that never saw reasoning: {off}"
        );
    }

    #[tokio::test]
    async fn every_history_thinking_part_rides_the_replay_in_order() {
        let body = captured_replay_body(
            true,
            vec![assistant_with_thinking(&["alpha pass", "beta pass"])],
        )
        .await;
        assert!(
            body.contains("\"reasoning_content\":\"alpha pass\\nbeta pass\""),
            "each history thinking part rides back joined in part order: {body}"
        );
    }

    #[tokio::test]
    async fn openai_body_with_replay_on_carries_only_live_turn_reasoning() {
        let prior_turn = Message::new(
            Role::Assistant,
            vec![MessagePart::tool_call(
                "call_done",
                "search",
                serde_json::json!({"q": "done"}),
            )],
        );
        let live_turn = assistant_with_thinking(&["the reasoning the model still needs"]);
        let body = captured_replay_body(true, vec![prior_turn, live_turn]).await;
        let occurrences = body.matches("\"reasoning_content\"").count();
        assert_eq!(
            occurrences, 1,
            "reasoning_content scopes per message — an engine-stripped history carries the \
             field exactly once, on the newest assistant message: {body}"
        );
        assert!(
            body.contains("\"reasoning_content\":\"the reasoning the model still needs\""),
            "the single occurrence is the live turn's trace: {body}"
        );
    }

    #[tokio::test]
    async fn the_tool_result_reasoning_payload_carries_no_source_indentation() {
        let history = vec![Message::new(
            Role::User,
            vec![
                MessagePart::ToolResult {
                    call_id: "call_1".to_string(),
                    name: "search".to_string(),
                    output: ToolContent::from_string("42"),
                    is_error: None,
                    retention: None,
                },
                MessagePart::Thinking {
                    text: "first pass".to_string(),
                    signature: None,
                    redacted: None,
                },
            ],
        )];
        let body = captured_replay_body(true, history).await;
        assert!(
            body.contains("[prior assistant reasoning]\\nfirst pass")
                && !body.contains("[prior assistant reasoning]\\n "),
            "the replayed reasoning payload is the marker line plus the trace, with no source indentation: {body}"
        );
    }

    #[tokio::test]
    async fn the_ladder_s_outer_rungs_reach_the_openai_wire() {
        let low = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::Low),
        )
        .await;
        assert!(
            low.contains("\"reasoning_effort\":\"low\""),
            "the Low rung maps to the provider's low label: {low}"
        );
        let xhigh = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::Xhigh),
        )
        .await;
        assert!(
            xhigh.contains("\"reasoning_effort\":\"xhigh\""),
            "the Xhigh rung rides the wire under its own name: {xhigh}"
        );
        let max = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::Max),
        )
        .await;
        assert!(
            max.contains("\"reasoning_effort\":\"max\"")
                && !max.contains("\"reasoning_effort\":\"high\""),
            "Max rides verbatim — no silent clamp to high: {max}"
        );
        let none = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::None),
        )
        .await;
        assert!(
            none.contains("\"reasoning_effort\":\"none\""),
            "the None rung is the wire's own off spelling: {none}"
        );
    }

    #[test]
    fn supports_model_override_is_the_honest_true() {
        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url("https://api.example.com/v1")
            .build()
            .expect("client builds");
        assert!(
            client.supports_model_override(),
            "the wire builds the body around the model a request names"
        );
    }

    #[tokio::test]
    async fn request_model_override_replaces_the_body_model_on_stream() {
        use futures::StreamExt;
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

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}"))
            .build()
            .unwrap();
        let options = crate::structured::RequestOptions::new().with_model("override-model");
        let mut stream =
            client.stream_messages_with_options(&crate::api::StreamRequest::new(vec![]), options);
        let _ = stream.next().await;
        let request = server.await.unwrap();
        assert!(
            request.contains("\"model\":\"override-model\""),
            "the streaming path must honor the per-request model override: {request}"
        );
    }

    #[tokio::test]
    async fn a_client_effort_default_reaches_the_non_streaming_wire() {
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

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}"))
            .thinking_effort(crate::structured::ThinkingEffort::Medium)
            .build()
            .unwrap();
        drop(
            client
                .create_message(&crate::api::StreamRequest::new(vec![]))
                .await,
        );
        let request = server.await.unwrap();
        assert!(
            request.contains("\"reasoning_effort\":\"medium\""),
            "the client-level effort default must reach the plain non-streaming wire too: {request}"
        );
    }

    #[tokio::test]
    async fn a_per_request_unset_inherits_the_client_default() {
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

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}"))
            .thinking_effort(crate::structured::ThinkingEffort::Medium)
            .build()
            .unwrap();
        drop(
            client
                .create_message_with_options(
                    &crate::api::StreamRequest::new(vec![]),
                    crate::structured::RequestOptions::new(),
                )
                .await,
        );
        let request = server.await.unwrap();
        assert!(
            request.contains("\"reasoning_effort\":\"medium\""),
            "an unset per-request effort inherits the client default — the per-request off is the `None` rung: {request}"
        );
    }

    #[tokio::test]
    async fn request_model_override_replaces_the_body_model() {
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

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}"))
            .build()
            .unwrap();
        let options = crate::structured::RequestOptions::new().with_model("override-model");
        drop(
            client
                .create_message_with_options(&crate::api::StreamRequest::new(vec![]), options)
                .await,
        );
        let request = server.await.unwrap();
        assert!(
            request.contains("\"model\":\"override-model\""),
            "the per-request override must replace the body's model field: {request}"
        );
    }

    #[tokio::test]
    async fn sse_data_line_without_space_is_parsed() {
        let data = "data:{\"ok\":true}\n\n";
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>(
                data.to_string().into(),
            )])),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let parsed = reader
            .next_openai_data()
            .await
            .expect("reader must not err");
        assert!(
            parsed.is_some(),
            "spec-legal 'data:' line must yield the payload, not be skipped"
        );
    }

    #[test]
    fn finish_without_done_marker_emits_no_message_stop() {
        // A stream whose body ended without `data: [DONE]` must not
        // complete cleanly: no MessageStop is emitted, so the handler
        // reads the missing terminal as truncation and routes the turn
        // through the failure ladder instead of committing it.
        let mut emitter = super::StreamEmitter::default();
        let chunk = super::OpenAiChunk::parse(
            r#"{"id":"c1","model":"m","choices":[{"delta":{"content":"partial"},"finish_reason":null}]}"#,
        )
        .unwrap();
        emitter.process_chunk(&chunk);
        let _ = emitter.drain();
        let events = emitter
            .finish()
            .expect("finish without a recorded error must be Ok");
        assert!(
            !events.iter().any(|e| matches!(e, StreamEvent::MessageStop)),
            "a bare EOF never masquerades as a clean completion"
        );
    }

    #[tokio::test]
    async fn compact_done_marker_terminates_the_stream() {
        let data = "data:[DONE]\n\n";
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>(
                data.to_string().into(),
            )])),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let parsed = reader
            .next_openai_data()
            .await
            .expect("reader must not err");
        assert_eq!(
            parsed, None,
            "the compact [DONE] marker must end the stream exactly like the spaced form"
        );
    }

    #[tokio::test]
    async fn bare_data_line_yields_empty_payload_then_next_chunk_parses() {
        let data = "data:\n\ndata:{\"ok\":1}\n\n";
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>(
                data.to_string().into(),
            )])),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let first = reader
            .next_openai_data()
            .await
            .expect("reader must not err");
        assert_eq!(
            first,
            Some(String::new()),
            "a bare data field carries an empty payload, not a skipped line"
        );
        let second = reader
            .next_openai_data()
            .await
            .expect("reader must not err");
        assert_eq!(
            second.as_deref(),
            Some("{\"ok\":1}"),
            "the chunk after a bare data line must still parse"
        );
        let third = reader
            .next_openai_data()
            .await
            .expect("reader must not err");
        assert_eq!(third, None, "the stream must end cleanly after the payload");
    }

    #[test]
    fn listing_entries_carry_ids_verbatim_stamps_and_curation() {
        let doc = serde_json::json!({
            "object": "list",
            "data": [
                { "id": "gpt-4o-mini", "object": "model", "created": 1_721_172_744_u64, "owned_by": "openai" },
                { "id": "who-knows", "object": "model" },
                { "object": "model" },
                { "id": "", "object": "model", "owned_by": "ghost" },
                { "id": "   ", "object": "model", "owned_by": "ghost" }
            ]
        });
        let models = OpenAiClient::parse_openai_models(&doc).expect("listing parses");
        assert_eq!(
            models.len(),
            2,
            "the entries without a usable id — absent, empty, whitespace — are \
             skipped, not guessed: set_model would refuse every one of them"
        );
        assert!(
            models.iter().all(|m| !m.id.trim().is_empty()),
            "no blank id survives into a selectable listing"
        );
        assert_eq!(models[0].id, "gpt-4o-mini");
        assert_eq!(
            models[0].created.as_deref(),
            Some("1721172744"),
            "the epoch stamp rides verbatim — the crate does not guess units"
        );
        assert_eq!(models[0].owned_by.as_deref(), Some("openai"));
        assert_eq!(
            models[0].metadata.context_window,
            Some(128_000),
            "a curated family keeps its published window through the listing"
        );
        assert_eq!(
            models[0].metadata.source,
            crate::api::probe::MetadataSource::Curated,
            "and the provenance says the number came from the table, not the wire"
        );
        assert_eq!(
            models[1].metadata,
            crate::api::probe::ModelMetadata::unreported(),
            "an id outside every family answers unreported"
        );
    }

    #[tokio::test]
    async fn the_openai_listing_rejects_an_oversized_body() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            drop(sock.read(&mut buf).await);
            // The padding pushes a still-valid catalog past the shared
            // ceiling, so refusing it is the only correct answer.
            let oversized = "y".repeat(super::super::MAX_RESPONSE_BODY);
            let body = format!(
                r#"{{"object":"list","data":[{{"id":"oversized","owned_by":"{oversized}"}}]}}"#
            );
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            drop(sock.write_all(head.as_bytes()).await);
            drop(sock.write_all(body.as_bytes()).await);
        });

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}/v1"))
            .build()
            .unwrap();
        let err = client
            .list_models()
            .await
            .expect_err("a catalog past the shared ceiling must fail, not be buffered into memory");
        assert!(
            err.to_string().contains("too large"),
            "the listing must reject through the shared bounded-body reader: {err}"
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn a_models_route_404_falls_back_to_ollama_tags() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut requests = Vec::new();
            for (body, status) in [
                (String::new(), "404 Not Found"),
                (
                    r#"{"models":[{"name":"  "},{"name":"llama3.1:latest","modified_at":"2025-01-01T00:00:00Z","size":4800000000}]}"#.to_string(),
                    "200 OK",
                ),
            ] {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                requests.push(String::from_utf8_lossy(&buf[..n]).into_owned());
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                );
                drop(sock.write_all(head.as_bytes()).await);
                drop(sock.write_all(body.as_bytes()).await);
            }
            requests
        });

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}/v1"))
            .with_model("llama3.1:latest")
            .build()
            .unwrap();
        let models = client
            .list_models()
            .await
            .expect("a server without the OpenAI route but with /api/tags must still list");
        assert_eq!(
            models.len(),
            1,
            "a blank Ollama name is skipped exactly as a blank OpenAI id is"
        );
        assert_eq!(models[0].id, "llama3.1:latest");
        assert_eq!(models[0].size_bytes, Some(4_800_000_000));
        assert_eq!(
            models[0].created.as_deref(),
            Some("2025-01-01T00:00:00Z"),
            "Ollama's modification time rides as the creation stamp verbatim"
        );
        assert_eq!(models[0].metadata.context_window, Some(128_000));

        let requests = server.await.unwrap();
        assert!(
            requests[0].contains("GET /v1/models"),
            "the OpenAI spelling is tried first: {}",
            requests[0]
        );
        assert!(
            requests[1].contains("GET /api/tags"),
            "the tags fallback sits at the server root, not under /v1: {}",
            requests[1]
        );
    }

    #[tokio::test]
    async fn a_fallback_body_without_a_models_array_is_a_failure_not_an_empty_catalog() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            // Two connections only: the 404 that opens the fallback and
            // the tags answer. A third request would hang this task, and
            // the listing must not chase one.
            let mut bodies = [
                (String::new(), "404 Not Found"),
                (r#"{"error":"upstream exploded"}"#.to_string(), "200 OK"),
            ]
            .into_iter();
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 1024];
            drop(sock.read(&mut buf).await);
            let (body, status) = bodies.next().unwrap();
            let head = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            drop(sock.write_all(head.as_bytes()).await);
            drop(sock.write_all(body.as_bytes()).await);
            drop(sock);
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 1024];
            drop(sock.read(&mut buf).await);
            let (body, status) = bodies.next().unwrap();
            let head = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            drop(sock.write_all(head.as_bytes()).await);
            drop(sock.write_all(body.as_bytes()).await);
        });

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}/v1"))
            .build()
            .unwrap();
        let err = client.list_models().await.expect_err(
            "a tags route that answered without speaking of models \
                         failed the listing — an empty success here would dress \
                         a broken proxy up as a clean empty deployment",
        );
        assert_eq!(
            crate::api::probe::ProbeClass::from_error(&err),
            crate::api::probe::ProbeClass::Other,
            "the malformed-body failure classifies Other"
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn a_failing_fallback_surfaces_the_original_refusal() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for (_, status) in [("", "404 Not Found"), ("", "401 Unauthorized")] {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 1024];
                drop(sock.read(&mut buf).await);
                let head = format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\n\r\n");
                drop(sock.write_all(head.as_bytes()).await);
            }
        });

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}/v1"))
            .build()
            .unwrap();
        let err = client
            .list_models()
            .await
            .expect_err("both spellings refused, so the listing fails");
        assert_eq!(
            err.http_status(),
            Some(404),
            "the primary route's refusal is the primary observation even when \
             the fallback answers differently: {err}"
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn the_ping_rides_the_tags_fallback_when_the_models_route_404s() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut requests = Vec::new();
            for (body, head) in [
                (String::new(), "404 Not Found".to_string()),
                (
                    r#"{"models":[]}"#.to_string(),
                    "200 OK\r\nx-request-id: tagger-1".to_string(),
                ),
            ] {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                requests.push(String::from_utf8_lossy(&buf[..n]).into_owned());
                let head = format!(
                    "HTTP/1.1 {head}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                );
                drop(sock.write_all(head.as_bytes()).await);
                drop(sock.write_all(body.as_bytes()).await);
            }
            requests
        });

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}/v1"))
            .build()
            .unwrap();
        let report = client
            .ping()
            .await
            .expect("a tags-only server is live, and the ping must read it that way");
        assert_eq!(
            report.request_id.as_deref(),
            Some("tagger-1"),
            "the report's forensics come from the response that proved liveness"
        );

        let requests = server.await.unwrap();
        assert!(
            requests[0].contains("GET /v1/models"),
            "the ping tries the OpenAI spelling first, like the listing: {}",
            requests[0]
        );
        assert!(
            requests[1].contains("GET /api/tags"),
            "and takes the same server-root fallback the listing takes: {}",
            requests[1]
        );
    }

    #[tokio::test]
    async fn a_failing_tags_fallback_surfaces_the_original_404_to_the_ping() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for (_, status) in [("", "404 Not Found"), ("", "500 Internal Server Error")] {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 1024];
                drop(sock.read(&mut buf).await);
                let head = format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\n\r\n");
                drop(sock.write_all(head.as_bytes()).await);
            }
        });

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}/v1"))
            .build()
            .unwrap();
        let err = client
            .ping()
            .await
            .expect_err("neither spelling answered, so the ping fails");
        assert_eq!(
            err.http_status(),
            Some(404),
            "the ping surfaces the primary route's refusal with its forensics, \
             exactly as the listing does: {err}"
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn the_ping_reports_the_answers_forensics() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 1024];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let head = "HTTP/1.1 200 OK\r\n\
                        x-request-id: pinger-1\r\n\
                        x-ratelimit-remaining: 7\r\n\
                        Content-Type: application/json\r\n\
                        Content-Length: 12\r\n\r\n";
            drop(sock.write_all(head.as_bytes()).await);
            drop(sock.write_all(b"{\"data\":[]}\n").await);
            String::from_utf8_lossy(&buf[..n]).into_owned()
        });

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}/v1"))
            .build()
            .unwrap();
        let report = client
            .ping()
            .await
            .expect("a serving listing route answers the ping");
        assert_eq!(
            report.request_id.as_deref(),
            Some("pinger-1"),
            "the id a support desk asks for reaches the health report"
        );
        assert_eq!(
            report
                .rate_limit
                .as_ref()
                .and_then(|snapshot| snapshot.remaining.as_deref()),
            Some("7"),
            "the quota state the answer carried reaches the health report"
        );
        // The probe shares the response plumbing every metered call uses, so
        // the client's documented rate-limit view reflects the probe's own
        // response — verbatim, as the headers spelled it.
        let seen = client
            .last_rate_limit()
            .expect("the probe response carried a rate-limit header");
        assert_eq!(seen.remaining.as_deref(), Some("7"));

        let request = server.await.unwrap();
        assert!(
            request.contains("GET /v1/models"),
            "the ping rides the metadata route, not a metered completion: {request}"
        );
    }

    #[tokio::test]
    async fn model_metadata_folds_the_disclosed_window_into_the_curation() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 1024];
            drop(sock.read(&mut buf).await);
            let body = r#"{"default_generation_settings":{"n_ctx":32768},"total_slots":1}"#;
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            drop(sock.write_all(head.as_bytes()).await);
            drop(sock.write_all(body.as_bytes()).await);
        });

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}/v1"))
            .with_model("gpt-4o-mini")
            .build()
            .unwrap();
        let metadata = client.model_metadata("gpt-4o-mini").await;
        assert_eq!(
            metadata.context_window,
            Some(32_768),
            "the window this deployment disclosed beats the family's published value"
        );
        assert_eq!(
            metadata.capabilities.tool_calling,
            Some(true),
            "the curated capabilities still ride along where the wire said nothing"
        );
        assert_eq!(
            metadata.source,
            crate::api::probe::MetadataSource::DisclosedAndCurated,
            "and the provenance names both contributors"
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn metadata_for_another_model_never_spends_a_probe() {
        // A listener nobody ever answers: if the metadata path probed
        // for a foreign model id, the call would stall to the probe
        // deadline instead of returning instantly.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}/v1"))
            .with_model("gpt-4o-mini")
            .build()
            .unwrap();
        let metadata = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            client.model_metadata("deepseek-chat"),
        )
        .await
        .expect("asking about a foreign model must not touch the socket");
        assert_eq!(metadata.context_window, Some(64_000));
        assert_eq!(
            metadata.source,
            crate::api::probe::MetadataSource::Curated,
            "pure curation — nothing was disclosed, because nothing was asked"
        );
    }

    #[tokio::test]
    async fn an_auth_failure_never_reaches_the_tags_fallback() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 1024];
            let _n = sock.read(&mut buf).await.unwrap_or(0);
            drop(
                sock.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
                    .await,
            );
            drop(sock);
            // Did a second connection (the tags fallback) ever arrive?
            tokio::time::timeout(std::time::Duration::from_millis(250), listener.accept())
                .await
                .is_ok()
        });

        let client = OpenAiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}/v1"))
            .build()
            .unwrap();
        let err = client
            .list_models()
            .await
            .expect_err("a rejected credential fails the listing");
        assert_eq!(
            crate::api::probe::ProbeClass::from_error(&err),
            crate::api::probe::ProbeClass::Auth,
            "the credential answer is the answer: {err}"
        );
        assert!(
            !server.await.unwrap(),
            "the fallback exists for a missing route (404), never to route around \
             a rejected credential"
        );
    }

    #[tokio::test]
    async fn the_listing_get_carries_the_bearer_credential() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let body = r#"{"data":[{"id":"gpt-4o","object":"model","owned_by":"openai"}]}"#;
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            drop(sock.write_all(head.as_bytes()).await);
            drop(sock.write_all(body.as_bytes()).await);
            String::from_utf8_lossy(&buf[..n]).into_owned()
        });

        let client = OpenAiClient::builder()
            .with_api_key("probe-bearer")
            .with_base_url(format!("http://{addr}/v1"))
            .build()
            .unwrap();
        let models = client
            .list_models()
            .await
            .expect("the OpenAI-shape listing is read verbatim");
        assert_eq!(models[0].id, "gpt-4o");
        assert_eq!(models[0].owned_by.as_deref(), Some("openai"));
        assert_eq!(
            models[0].metadata.context_window,
            Some(128_000),
            "the curated family value rides the listing entry"
        );

        let request = server.await.unwrap();
        assert!(
            request.contains("GET /v1/models"),
            "the listing route: {request}"
        );
        assert!(
            request.contains("authorization: Bearer probe-bearer")
                || request.contains("authorization: bearer probe-bearer"),
            "the listing GET carries the same bearer credential a completion \
             sends: {request}"
        );
    }

    #[test]
    fn provider_tools_spell_as_one_web_search_options_object() {
        use crate::tool::provider::ProviderToolDefinition;
        assert_eq!(
            encode_provider_tools(&[]).unwrap(),
            None,
            "no definitions: the field is omitted"
        );
        assert_eq!(
            encode_provider_tools(&[ProviderToolDefinition::new("web_search").with_name("web")])
                .unwrap(),
            Some(serde_json::json!({})),
            "a null config is an empty object, and a name has no carrier"
        );
        assert_eq!(
            encode_provider_tools(&[ProviderToolDefinition::new("web_search")
                .with_config(serde_json::json!({ "search_context_size": "medium" })),])
            .unwrap(),
            Some(serde_json::json!({ "search_context_size": "medium" })),
            "an object config is the object itself"
        );
        let other = encode_provider_tools(&[ProviderToolDefinition::new("google_search")])
            .expect_err("a kind this wire cannot spell is refused, never dropped");
        assert!(
            matches!(&other, ApiError::Config(message) if message.contains("google_search")),
            "{other:?}"
        );
        let twice = encode_provider_tools(&[
            ProviderToolDefinition::new("web_search"),
            ProviderToolDefinition::new("web_search"),
        ])
        .expect_err("the field names one search");
        assert!(
            matches!(&twice, ApiError::Config(message) if message.contains("twice")),
            "{twice:?}"
        );
        let unshapely = encode_provider_tools(&[
            ProviderToolDefinition::new("web_search").with_config(serde_json::json!([]))
        ])
        .expect_err("a config that is not an object cannot be the options object");
        assert!(
            matches!(&unshapely, ApiError::Config(message) if message.contains("not an object")),
            "{unshapely:?}"
        );
    }

    #[test]
    fn web_search_options_ride_the_body_only_when_a_tool_spelled_them() {
        let msgs = vec![Message::user("search for it")];
        let plain = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        )
        .to_json(false);
        assert!(
            plain.get("web_search_options").is_none(),
            "the default body omits the field"
        );
        let searched = RequestBody::build(
            "gpt-4o",
            &msgs,
            None,
            None,
            None,
            &ToolConstraint::None,
            false,
        )
        .with_web_search_options(
            encode_provider_tools(&[crate::tool::provider::ProviderToolDefinition::new(
                "web_search",
            )])
            .unwrap(),
        )
        .to_json(true);
        assert_eq!(searched["web_search_options"], serde_json::json!({}));
        assert_eq!(
            searched["messages"].as_array().map(Vec::len),
            Some(1),
            "and nothing else moves"
        );
    }

    #[test]
    fn a_provider_event_is_dropped_on_the_openai_wire_whatever_its_provider() {
        let message = Message::new(
            Role::Assistant,
            vec![
                MessagePart::provider_event(
                    "openai",
                    "url_citation",
                    serde_json::json!({ "type": "url_citation", "url": "https://example.com" }),
                ),
                MessagePart::provider_event(
                    "anthropic",
                    "server_tool_use",
                    serde_json::json!({ "type": "server_tool_use", "id": "srvtoolu_1" }),
                ),
                MessagePart::text("an answer"),
            ],
        );
        assert_eq!(
            convert_message(&message, false),
            vec![serde_json::json!({ "role": "assistant", "content": "an answer" })],
            "the citations stay in the history for the host; the wire carries no annotations back"
        );
    }

    #[test]
    fn annotations_become_provider_events_after_the_content() {
        let citation = serde_json::json!({
            "type": "url_citation",
            "url_citation": {
                "url": "https://rust-lang.org",
                "title": "Rust",
                "start_index": 0,
                "end_index": 4
            }
        });
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Rust is a language.",
                    "annotations": [citation]
                },
                "finish_reason": "stop"
            }]
        });
        let response = OpenAiClient::build_response(&raw).unwrap();
        let parts = &response.message.parts;
        assert_eq!(parts.len(), 2);
        assert!(parts[0].is_text());
        assert_eq!(
            parts[1].as_provider_event().map(|(provider, kind, data)| (
                provider,
                kind,
                data.clone()
            )),
            Some(("openai", "url_citation", citation)),
            "the annotation rides verbatim under its own type"
        );
        assert!(response.message.tool_call_parts().is_empty());
    }

    #[test]
    fn a_tool_call_is_assembled_before_the_annotation_that_follows_it() {
        // The accumulator appends a part when it stops, and a tool part
        // stays open until the finish. An annotation forwarded the moment
        // it arrived would stop first and land ahead of the tool call —
        // the reverse of the non-streaming shape. Held until the finish,
        // it lands after, and the assembled sequence reads text, tool,
        // citation.
        let mut em = StreamEmitter::default();
        em.process_chunk(
            &OpenAiChunk::parse(
                &serde_json::json!({
                    "id": "c1", "model": "gpt-5",
                    "choices": [{"delta": {"content": "Let me look."}, "finish_reason": null}]
                })
                .to_string(),
            )
            .unwrap(),
        );
        em.process_chunk(&OpenAiChunk::parse(&serde_json::json!({
            "id": "c1", "model": "gpt-5",
            "choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1",
                "function": {"name": "lookup", "arguments": "{}"}}]}, "finish_reason": null}]
        }).to_string()).unwrap());
        em.process_chunk(
            &OpenAiChunk::parse(
                &serde_json::json!({
                    "id": "c1", "model": "gpt-5",
                    "choices": [{"delta": {"annotations": [{"type": "url_citation",
                        "url_citation": {"url": "https://example.com"}}]}, "finish_reason": null}]
                })
                .to_string(),
            )
            .unwrap(),
        );
        em.mark_done();
        let mut events = em.drain();
        events.extend(em.finish().unwrap());
        let mut accumulated = crate::stream::StreamAccumulator::new();
        for event in &events {
            accumulated.process(event).unwrap();
        }
        let message = accumulated.build();
        let kinds: Vec<&str> = message
            .parts
            .iter()
            .map(|part| match part {
                MessagePart::Text { .. } => "text",
                MessagePart::ToolCall { .. } => "tool",
                MessagePart::ProviderEvent { kind, .. } => kind.as_str(),
                _ => "other",
            })
            .collect();
        assert_eq!(
            kinds,
            ["text", "tool", "url_citation"],
            "the assembled order matches the non-streaming parser: {:?}",
            message.parts
        );
        assert_eq!(message.tool_call_parts().len(), 1);
    }

    #[test]
    fn an_empty_annotations_array_does_not_close_the_lanes_or_flush_a_split_delimiter() {
        // A reasoning fragment ending in half the `</think>` delimiter must
        // stay pending until the next fragment completes it. The wire sends
        // `annotations: []` on chunks that carry none; that must not be
        // mistaken for an annotation, close the content lanes, and flush the
        // half delimiter as thinking — which would leave the visible answer
        // classified as reasoning for the rest of the stream.
        let message = message_from_reasoning_chunks(&[
            &reasoning_chunk("mulling over it </thin"),
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"annotations":[]},"finish_reason":null}]}"#,
            &reasoning_chunk("k>the answer"),
        ]);
        let text = message.text_content();
        assert!(
            text.contains("the answer") && !text.contains("</thin") && !text.contains("k>"),
            "the completed delimiter turned the tail into visible text: {text:?}"
        );
        let thinking = message.parts.iter().find_map(|part| match part {
            MessagePart::Thinking { text, .. } => Some(text.clone()),
            _ => None,
        });
        assert_eq!(
            thinking.as_deref(),
            Some("mulling over it "),
            "the reasoning before the delimiter is thinking, and the delimiter itself is neither"
        );
    }

    #[test]
    fn a_streamed_annotation_lands_whole_above_the_tool_indices() {
        let mut em = StreamEmitter::default();
        let tool = OpenAiChunk::parse(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":null}]}"#,
        )
        .unwrap();
        em.process_chunk(&tool);
        em.drain();
        let citation = serde_json::json!({ "type": "url_citation", "url_citation": { "url": "https://example.com" } });
        let annotated = OpenAiChunk::parse(
            &serde_json::json!({
                "id": "c1", "model": "gpt-4o",
                "choices": [{"delta": {"annotations": [citation]}, "finish_reason": "stop"}]
            })
            .to_string(),
        )
        .unwrap();
        em.process_chunk(&annotated);
        let events = em.drain();
        let start = events
            .iter()
            .find_map(|event| match event {
                StreamEvent::PartStart(start) => Some(start),
                _ => None,
            })
            .expect("the annotation opens a part");
        assert_eq!(
            start.index, 1,
            "above the tool index the stream named: {events:?}"
        );
        assert_eq!(
            start
                .part
                .as_ref()
                .and_then(MessagePart::as_provider_event)
                .map(|(provider, kind, _)| (provider, kind)),
            Some(("openai", "url_citation"))
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event, StreamEvent::PartStop { index: Some(1) })),
            "and its own stop follows: {events:?}"
        );
    }
}
