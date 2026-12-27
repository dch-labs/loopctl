//! Google Gemini API client.
//!
//! Implements [`ApiClient`] by translating between the framework's
//! [`StreamEvent`] protocol and the Gemini Streaming Generate Content
//! API (SSE format).
//!
//! # Construction
//!
//! ```rust,ignore
//! // ignore — constructing the client reads its credential from the environment
//! use loopctl::provider::GeminiClient;
//!
//! // From environment (GEMINI_API_KEY or GOOGLE_API_KEY):
//! let client = GeminiClient::from_env()?;
//!
//! // Explicit:
//! let client = GeminiClient::builder()
//!     .with_api_key("AIza...")
//!     .with_model("gemini-2.0-flash")
//!     .build()?;
//! ```

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use futures::stream::Stream;
use serde_json::Value;
use std::time::Duration;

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
use crate::transport::{Header, HttpTransport, TransportResponse};

/// Default Generative Language API endpoint used when a builder sets none.
///
/// Points at the stable `v1beta` surface; `streamGenerateContent` and
/// `generateContent` are appended per request.
const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Model served when a builder or environment names none.
///
/// A fast general-purpose default; override with
/// [`with_model`](GeminiClientBuilder::with_model).
const DEFAULT_MODEL: &str = "gemini-2.0-flash";

/// Framework-side part index assigned to the text lane in stream
/// events.
///
/// Text fragments from any Gemini part position land here — the
/// extractor walks every part of a candidate rather than expecting the
/// answer in the first.
const TEXT_PART_INDEX: usize = 0;

/// Framework-side part index assigned to the thinking lane in stream
/// events.
///
/// Thinking fragments from any part position land here; a model that
/// emits none simply yields no thinking deltas.
const THINKING_PART_INDEX: usize = 1;

/// A Google Gemini API client with streaming support.
///
/// Implements [`ApiClient`] by translating between the framework's
/// [`StreamEvent`] protocol and the Gemini Streaming Generate Content API.
pub struct GeminiClient {
    /// The transport every request is sent through.
    ///
    /// The reqwest carrier over the configured client unless a host
    /// installed its own with
    /// [`with_transport`](GeminiClientBuilder::with_transport); created once
    /// at build time and shared by every request, so the connection pool
    /// underneath is reused.
    transport: Arc<dyn HttpTransport>,

    /// The host's wire tap, installed with
    /// [`with_wire_tap`](GeminiClientBuilder::with_wire_tap) under the `wire-tap`
    /// feature; `None` sends and reads as the client always has.
    #[cfg(feature = "wire-tap")]
    wire_tap: Option<std::sync::Arc<dyn super::wire::WireTap>>,

    /// The Gemini API key used for authentication.
    ///
    /// Sent as the `x-goog-api-key` header on every request. Set via
    /// [`GeminiClientBuilder::api_key`].
    api_key: String,

    /// The base URL for API requests.
    ///
    /// The streaming endpoint is `{base_url}/models/{model}:streamGenerateContent`
    /// and the non-streaming endpoint is `{base_url}/models/{model}:generateContent`.
    /// Defaults to `https://generativelanguage.googleapis.com/v1beta`.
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

    /// Whether to request thought summaries from reasoning-capable models.
    ///
    /// When `true`, every request body gets
    /// `generationConfig.thinkingConfig.includeThoughts = true`. The Gemini
    /// API rejects `thinkingConfig` with `400 INVALID_ARGUMENT` on models
    /// that don't support thinking, so this is opt-in — the caller must know
    /// their model is reasoning-capable (e.g. Gemini 2.5 Pro/Flash, Gemini 3)
    /// before enabling it. Defaults to `false`. Set via
    /// [`GeminiClientBuilder::include_thoughts`].
    include_thoughts: bool,

    /// The client-level thinking-effort default.
    ///
    /// `None` (the default) sends no `thinkingBudget`; when set, every
    /// request carries the level's budget in
    /// `generationConfig.thinkingConfig` (per
    /// [`ThinkingEffort`](crate::structured::ThinkingEffort)'s table)
    /// unless the request carries its own
    /// [`RequestOptions::effort`](crate::structured::RequestOptions::effort).
    /// Set via [`GeminiClientBuilder::thinking_effort`].
    thinking_effort: Option<crate::structured::ThinkingEffort>,

    /// The rate-limit snapshot from the most recent response.
    ///
    /// Advisory state refreshed per response by
    /// [`post_json_checked`](super::post_json_checked); read through
    /// [`last_rate_limit`](Self::last_rate_limit). A clone of this slot
    /// rides each streaming task so a stream's response updates the
    /// accessor on the client itself.
    rate_limit: super::RateLimitSlot,
}

impl GeminiClient {
    /// The rate-limit snapshot from the most recent response, if the
    /// provider sent one.
    ///
    /// Advisory only, refreshed per response — including failed ones, so
    /// a 429's `x-ratelimit-remaining` is readable right after the error
    /// — and cleared to `None` by the next response that reports no
    /// family. `None` is **unreported**, never a measured zero. See
    /// [`RateLimitSnapshot`](crate::api::error::RateLimitSnapshot).
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use loopctl::provider::GeminiClient;
    ///
    /// let client = GeminiClient::builder()
    ///     .with_api_key("test-key")
    ///     .build()
    ///     .expect("the builder needs only static fields");
    /// // Before any response: unreported — None, never a zero figure.
    /// assert!(client.last_rate_limit().is_none());
    /// ```
    #[must_use]
    pub fn last_rate_limit(&self) -> Option<crate::api::error::RateLimitSnapshot> {
        self.rate_limit.last()
    }

    /// Create a builder for configuring a [`GeminiClient`].
    ///
    /// Returns a [`GeminiClientBuilder`] with sensible defaults. The only
    /// required field is `api_key`; everything else has a production-ready
    /// default. Call `.with_api_key(...).build()` to finish, or chain additional
    /// setters for custom configuration.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use loopctl::provider::GeminiClient;
    ///
    /// let client = GeminiClient::builder()
    ///     .with_api_key("AI...")
    ///     .with_model("gemini-2.0-flash")
    ///     .build()
    /// .unwrap();
    /// ```
    #[must_use]
    pub fn builder() -> GeminiClientBuilder {
        GeminiClientBuilder::default()
    }

    /// Create a client from environment variables.
    ///
    /// Reads the following variables:
    ///
    /// - `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) — **required**. The API key
    ///   for authentication.
    /// - `GEMINI_BASE_URL` — optional. Defaults to
    ///   `https://generativelanguage.googleapis.com/v1beta`.
    /// - `GEMINI_MODEL` — optional. Defaults to `gemini-2.0-flash`.
    ///
    /// This is a convenience constructor that delegates to
    /// [`builder`](Self::builder) with the env vars as setter arguments.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if no API key is found.
    pub fn from_env() -> Result<Self, ApiError> {
        let api_key = std::env::var("GEMINI_API_KEY")
            .or_else(|_| std::env::var("GOOGLE_API_KEY"))
            .map_err(|_| ApiError::auth_invalid_key("GEMINI_API_KEY not set"))?;
        let base_url = std::env::var("GEMINI_BASE_URL").unwrap_or_else(|_| DEFAULT_BASE_URL.into());
        let model = std::env::var("GEMINI_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.into());

        Self::builder()
            .with_api_key(api_key)
            .with_base_url(base_url)
            .with_model(model)
            .build()
    }

    /// Build the streaming Generate Content URL for one resolved model.
    ///
    /// Gemini puts the model in the URL path — the caller resolves it (the
    /// client's current model, or a per-request override from
    /// [`RequestOptions::model`](crate::structured::RequestOptions::model)).
    /// The API key is sent via the `x-goog-api-key` header, never as a
    /// query parameter.
    fn stream_url_for_model(&self, model: &str) -> String {
        format!(
            "{}/models/{model}:streamGenerateContent?alt=sse",
            self.base_url
        )
    }

    /// Build the non-streaming Generate Content URL for the current model.
    ///
    /// Constructs `{base_url}/models/{model}:generateContent`. The API key
    /// is sent via the `x-goog-api-key` header, not in the URL. Used by
    /// [`ApiClient::create_message`] and its `*_with_options` variant.
    fn generate_url(&self) -> String {
        let model = crate::error::recover_guard(self.model.lock()).clone();
        self.generate_url_for_model(&model)
    }

    /// Build the non-streaming Generate Content URL for one resolved model.
    ///
    /// Shared by the client-model path and the per-request override path
    /// (see [`stream_url_for_model`](Self::stream_url_for_model)).
    fn generate_url_for_model(&self, model: &str) -> String {
        format!("{}/models/{model}:generateContent", self.base_url)
    }

    /// GET the model catalog under the probe transport.
    ///
    /// `{base}/models` (`/v1beta/models` on the default endpoint) with
    /// the `x-goog-api-key` credential — the probe deadline, rate-limit
    /// slot recording, and full failure classification come from
    /// [`get_checked`](super::get_checked), so a probe reads an expired
    /// key or a quota throttle with the same variants a generation
    /// failure carries.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::auth_invalid_key`] when the key cannot form
    /// a header value, [`ApiError::http`] on transport failure or probe
    /// deadline, or the classified variant for a non-success status.
    async fn fetch_model_listing(
        &self,
    ) -> Result<(TransportResponse, super::wire::WireTapExchange), ApiError> {
        let key_header = key_header(&self.api_key)?;
        let url = format!("{}/models", self.base_url);
        super::get_checked(
            self.transport.as_ref(),
            &url,
            vec![key_header],
            Some(&self.rate_limit),
            &self.wire_slot(),
        )
        .await
    }

    /// Map a `models` catalog document to listing entries.
    ///
    /// `models[].name` is a resource path (`models/gemini-2.5-pro`);
    /// the usable id is its last segment — what the generateContent
    /// URL wants. This is the one hosted listing that discloses facts:
    /// `inputTokenLimit` lands as a **disclosed** context window,
    /// merged over the curated opinion so the wire number wins and the
    /// provenance marker says exactly that.
    ///
    /// `nextPageToken` marks a further page; continuation is not
    /// followed — the first page is this surface's documented bound
    /// (see [`ApiClient::list_models`](crate::api::ApiClient::list_models)),
    /// so a completed page-one answer is complete *within that bound*.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::api`] when the answered body carries no
    /// `models` array — a document that never spoke of models is a
    /// failure, never an empty catalog.
    fn parse_models(
        value: &serde_json::Value,
    ) -> Result<Vec<crate::api::probe::ModelInfo>, ApiError> {
        use crate::api::probe::{ModelInfo, ModelMetadata, curated_model_metadata};
        let entries = super::listing_entries(value, &["models"], "model listing")?;
        Ok(entries
            .iter()
            .filter_map(|entry| {
                let name = entry.get("name").and_then(serde_json::Value::as_str)?;
                let speaks_generation = match entry.get("supportedGenerationMethods") {
                    Some(serde_json::Value::Array(methods)) => methods
                        .iter()
                        .any(|method| method.as_str() == Some("generateContent")),
                    _ => true,
                };
                if !speaks_generation {
                    return None;
                }
                let id = name.rsplit('/').next().unwrap_or(name);
                let disclosed = entry
                    .get("inputTokenLimit")
                    .and_then(serde_json::Value::as_u64)
                    .map(ModelMetadata::disclosed_context_window);
                let metadata =
                    ModelMetadata::merged(disclosed.as_ref(), curated_model_metadata(id).as_ref());
                let mut info = ModelInfo::new(id).with_metadata(metadata);
                if let Some(display) = entry.get("displayName").and_then(serde_json::Value::as_str)
                {
                    info = info.with_display_name(display);
                }
                Some(info)
            })
            .collect())
    }

    /// Build a typed [`NonStreamingResponse`] from Gemini's native JSON.
    ///
    /// Reads `candidates[0].content.parts` into [`MessagePart`]s: each `text`
    /// field becomes a [`MessagePart::Text`] part and each `functionCall`
    /// becomes a [`MessagePart::ToolCall`] with its `id` preserved when
    /// present (Gemini 3 assigns a unique id per call; older versions omit
    /// it, in which case the id defaults to an empty string) and its `args`
    /// normalized by [`normalize_function_args`] (absent or `null` becomes
    /// an empty object). Parts flagged `thought: true` become
    /// [`MessagePart::Thinking`] parts carrying their text and, when the
    /// response holds one, their `thoughtSignature` verbatim — the same
    /// parts the streaming path routes to the thinking lane, so the two
    /// transports yield identical reasoning for parts carrying no
    /// `functionCall` (a thought part carrying neither text nor a
    /// signature yields nothing; the streaming arm dispatches a
    /// call-carrying part before its text lane, so a mixed part's text
    /// rides this transport only). A single
    /// part may hold both `text` and `functionCall`, in which case it yields
    /// two parts. A `groundingMetadata` object on the candidate — what a
    /// Google Search turn reports its grounding with — becomes one
    /// [`MessagePart::ProviderEvent`] after the parts, carrying the object
    /// verbatim. Maps `candidates[0].finishReason` to a [`StreamStopReason`]
    /// using the same mapping the streaming emitter applies: `"MAX_TOKENS"` →
    /// `MaxTokens`, anything else (including the `"STOP"` default) →
    /// `EndTurn`. Reads `usageMetadata.promptTokenCount` and
    /// `candidatesTokenCount` (plus `thoughtsTokenCount`) into [`Usage`],
    /// returning `None` when the object is absent or all-zero.
    fn build_response(raw: &Value) -> crate::api::NonStreamingResponse {
        let mut parts: Vec<MessagePart> = Vec::new();
        if let Some(content_parts) = raw
            .pointer("/candidates/0/content/parts")
            .and_then(|p| p.as_array())
        {
            for part in content_parts {
                let is_thought = part
                    .get("thought")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let part_signature = part.get("thoughtSignature").and_then(Value::as_str);
                if is_thought {
                    let text = part.get("text").and_then(Value::as_str).unwrap_or("");
                    let signature = part_signature.filter(|_| part.get("functionCall").is_none());
                    if !text.is_empty() || signature.is_some() {
                        parts.push(MessagePart::Thinking {
                            text: text.to_string(),
                            signature: signature.map(str::to_string),
                            redacted: None,
                        });
                    }
                } else {
                    let text = part.get("text").and_then(|t| t.as_str());
                    let signature = part_signature.filter(|_| part.get("functionCall").is_none());
                    if let Some(signature) = signature {
                        parts.push(MessagePart::Thinking {
                            text: String::new(),
                            signature: Some(signature.to_string()),
                            redacted: None,
                        });
                    }
                    if let Some(text) = text {
                        parts.push(MessagePart::text(text));
                    }
                }
                if let Some(fc) = part.get("functionCall") {
                    let id = fc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    let name = fc.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let input = normalize_function_args(fc);
                    parts.push(MessagePart::tool_call_with_signature(
                        id,
                        name,
                        input,
                        part_signature.map(str::to_string),
                    ));
                }
            }
        }
        if let Some(grounding) = raw
            .pointer("/candidates/0/groundingMetadata")
            .filter(|grounding| grounding.is_object())
        {
            parts.push(MessagePart::provider_event(
                "gemini",
                "grounding_metadata",
                grounding.clone(),
            ));
        }
        let reason = raw
            .pointer("/candidates/0/finishReason")
            .and_then(|r| r.as_str())
            .unwrap_or("STOP");
        let stop_reason = match reason {
            "MAX_TOKENS" => StreamStopReason::MaxTokens,
            _ => StreamStopReason::EndTurn,
        };
        let usage = extract_usage(raw);
        crate::api::NonStreamingResponse {
            message: Message::new(Role::Assistant, parts),
            stop_reason,
            usage,
        }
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

    /// Send a POST request and return the raw response.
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
    async fn post_content(
        transport: &dyn HttpTransport,
        url: &str,
        api_key: &str,
        body: &Value,
        rate_limit: Option<&super::RateLimitSlot>,
        wire: &super::wire::WireSlot,
    ) -> Result<(TransportResponse, super::wire::WireTapExchange), ApiError> {
        let key_header = key_header(api_key)?;
        super::post_json_checked(transport, url, vec![key_header], body, rate_limit, wire).await
    }
}

/// The `x-goog-api-key` header for one Gemini key, marked sensitive.
///
/// The single construction site for the credential header the generation
/// path and the model listing both send: the mark keeps the key out of
/// debug output and of HTTP/2's header-compression table.
///
/// # Errors
///
/// Returns [`ApiError::auth_invalid_key`] when the key cannot form a header
/// value (non-ASCII or control characters).
fn key_header(api_key: &str) -> Result<Header, ApiError> {
    reqwest::header::HeaderValue::from_str(api_key)
        .map_err(|e| ApiError::auth_invalid_key(format!("invalid api key header: {e}")))?;
    Ok(Header::sensitive("x-goog-api-key", api_key))
}

/// Normalize a function call's `args` field into the tool-call input.
///
/// Gemini omits `args` for parameterless calls, and some Gemini-compatible
/// frontends send an explicit `null`; both mean "no arguments" and become an
/// empty object, so tool executors always receive an object to read. Any
/// other value passes through verbatim — a non-object `args` is malformed
/// wire data, and silently rewriting it would hide it.
fn normalize_function_args(func_call: &Value) -> Value {
    match func_call.get("args") {
        Some(Value::Object(map)) => Value::Object(map.clone()),
        Some(Value::Null) | None => serde_json::json!({}),
        Some(other) => other.clone(),
    }
}

/// Extract token [`Usage`] from Gemini's native `usageMetadata` object.
///
/// Reads `usageMetadata.promptTokenCount` for input tokens, sums
/// `candidatesTokenCount` plus `thoughtsTokenCount` for output (the
/// reasoning share rides inside the output, exposed separately as the
/// reasoning class), and reads `cachedContentTokenCount` into the
/// cached share — a subset of the prompt count Gemini already includes,
/// so no normalization is needed. Counts above `u32::MAX` saturate,
/// matching the streaming latch, so one wire value reads the same on
/// both paths. Returns `None` when the `usageMetadata` object is absent
/// or when all counts are zero, matching the convention used by the
/// streaming emitter in `extract_finish_reason`.
fn extract_usage(raw: &Value) -> Option<Usage> {
    let usage = raw.pointer("/usageMetadata")?;
    let input = usage
        .get("promptTokenCount")
        .and_then(Value::as_u64)
        .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX));
    let cached = usage
        .get("cachedContentTokenCount")
        .and_then(Value::as_u64)
        .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX));
    let output = usage
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX));
    let thoughts = usage
        .get("thoughtsTokenCount")
        .and_then(Value::as_u64)
        .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX));
    let total_output = output.saturating_add(thoughts);
    (input > 0 || total_output > 0).then(|| {
        Usage::new(input, total_output)
            .with_cached_input(cached)
            .with_reasoning(thoughts)
    })
}

impl ApiClient for GeminiClient {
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
        true
    }

    fn supports_tool_constraints(&self) -> bool {
        true
    }

    fn list_models(
        &self,
    ) -> Pin<
        Box<dyn Future<Output = Result<Vec<crate::api::probe::ModelInfo>, ApiError>> + Send + '_>,
    > {
        Box::pin(async move {
            let (response, mut exchange) = self.fetch_model_listing().await?;
            let body = match super::read_bounded_body(response).await {
                Ok(body) => body,
                Err(error) => return Err(exchange.fail(error)),
            };
            exchange.on_chunk("", &body);
            let value: serde_json::Value = serde_json::from_slice(&body)
                .map_err(|error| exchange.report_error(error.into()))?;
            let models =
                Self::parse_models(&value).map_err(|error| exchange.report_error(error))?;
            exchange.end_ok();
            Ok(models)
        })
    }

    fn ping(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<crate::api::probe::PingReport, ApiError>> + Send + '_>>
    {
        Box::pin(async move {
            let started = std::time::Instant::now();
            let (response, exchange) = self.fetch_model_listing().await?;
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

    fn stream_messages(
        &self,
        request: &crate::api::StreamRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<StreamEvent, ApiError>> + Send + 'static>> {
        self.stream_messages_with_options(request, crate::structured::RequestOptions::default())
    }

    fn create_message(
        &self,
        request: &crate::api::StreamRequest,
    ) -> Pin<Box<dyn Future<Output = Result<crate::api::NonStreamingResponse, ApiError>> + Send + '_>>
    {
        if let Err(error) = super::ensure_carried(
            &request.messages,
            "gemini",
            super::CarriedMedia::ImagesAndDocuments,
        ) {
            return Box::pin(async move { Err(error) });
        }
        let system = request.system.clone();
        let tools = request.tools.clone();
        let body = build_request_body(
            &request.messages,
            system.as_deref(),
            tools.as_deref(),
            None,
            &ToolConstraint::None,
            self.include_thoughts,
            self.thinking_effort,
        );
        let url = self.generate_url();

        Box::pin(async move {
            let (resp, mut exchange) = Self::post_content(
                self.transport.as_ref(),
                &url,
                &self.api_key,
                &body,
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
            let response = Self::build_response(&raw);
            exchange.end_ok();
            Ok(response)
        })
    }

    fn stream_messages_with_options(
        &self,
        request: &crate::api::StreamRequest,
        options: crate::structured::RequestOptions,
    ) -> Pin<Box<dyn Stream<Item = Result<StreamEvent, ApiError>> + Send + 'static>> {
        #[cfg(feature = "grammar")]
        if matches!(&options.tool_constraint, ToolConstraint::Grammar(_)) {
            return Box::pin(futures::stream::once(async move {
                Err(grammar_unsupported_error())
            }));
        }
        if options.response_format.as_ref().is_some_and(|rf| rf.strict) {
            return Box::pin(futures::stream::once(async move {
                Err(strict_unsupported_error("Gemini"))
            }));
        }
        let provider_tools = match super::ensure_carried(
            &request.messages,
            "gemini",
            super::CarriedMedia::ImagesAndDocuments,
        )
        .and_then(|()| encode_provider_tools(&options.provider_tools))
        {
            Ok(tools) => tools,
            Err(error) => return Box::pin(futures::stream::once(async move { Err(error) })),
        };
        let system = request.system.clone();
        let tools = request.tools.clone();
        let rf = options.response_format.as_ref();
        let mut body = build_request_body(
            &request.messages,
            system.as_deref(),
            tools.as_deref(),
            rf,
            &options.tool_constraint,
            self.include_thoughts,
            options.effort.or(self.thinking_effort),
        );
        super::append_provider_tools(&mut body, &provider_tools);
        let model = options
            .model
            .clone()
            .unwrap_or_else(|| crate::error::recover_guard(self.model.lock()).clone());
        let url = self.stream_url_for_model(&model);
        let transport = Arc::clone(&self.transport);
        let api_key = self.api_key.clone();
        let rate_limit = self.rate_limit.clone();
        let tap = self.wire_slot();

        Box::pin(async_stream::try_stream! {
            let (resp, mut exchange) =
                Self::post_content(transport.as_ref(), &url, &api_key, &body, Some(&rate_limit), &tap)
                    .await?;
            let meta = crate::provider::forensics::capture_provider_meta(&resp.headers);
            let mut sse = SseReader::new(resp);
            let mut emitter = StreamEmitter::default();

            loop {
                let next = sse
                    .next_gemini_data(|frame| exchange.on_chunk("", frame))
                    .await;
                let Some(data) =
                    next.map_err(|error| exchange.report_error(error.with_provider_meta(meta.clone())))?
                else {
                    break;
                };
                emitter.process_chunk(&data);
                if emitter.error_recorded() {
                    let frame = sse.take_frame();
                    if !frame.is_empty() {
                        exchange.on_chunk("", &frame);
                    }
                    break;
                }
                let events = emitter.drain();
                if events
                    .iter()
                    .any(|ev| matches!(ev, StreamEvent::MessageStop))
                {
                    std::mem::take(&mut exchange).end_ok();
                }
                for ev in events {
                    yield ev;
                }
            }

            let finish = emitter
                .finish()
                .map_err(|error| exchange.report_error(error.with_provider_meta(meta.clone())))?;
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
        #[cfg(feature = "grammar")]
        if matches!(&options.tool_constraint, ToolConstraint::Grammar(_)) {
            return Box::pin(async move { Err(grammar_unsupported_error()) });
        }
        if options.response_format.as_ref().is_some_and(|rf| rf.strict) {
            return Box::pin(async move { Err(strict_unsupported_error("Gemini")) });
        }
        let provider_tools = match super::ensure_carried(
            &request.messages,
            "gemini",
            super::CarriedMedia::ImagesAndDocuments,
        )
        .and_then(|()| encode_provider_tools(&options.provider_tools))
        {
            Ok(tools) => tools,
            Err(error) => return Box::pin(async move { Err(error) }),
        };
        let system = request.system.clone();
        let tools = request.tools.clone();
        let response_format = options.response_format.as_ref();
        let mut body = build_request_body(
            &request.messages,
            system.as_deref(),
            tools.as_deref(),
            response_format,
            &options.tool_constraint,
            self.include_thoughts,
            options.effort.or(self.thinking_effort),
        );
        super::append_provider_tools(&mut body, &provider_tools);
        let model = options
            .model
            .clone()
            .unwrap_or_else(|| crate::error::recover_guard(self.model.lock()).clone());
        let url = self.generate_url_for_model(&model);
        Box::pin(async move {
            let (resp, mut exchange) = Self::post_content(
                self.transport.as_ref(),
                &url,
                &self.api_key,
                &body,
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
            let response = Self::build_response(&raw);
            exchange.end_ok();
            Ok(response)
        })
    }
}

/// Builder for [`GeminiClient`].
///
/// Created via [`GeminiClientBuilder::default`] or
/// [`GeminiClient::builder`]. All fields have sensible defaults except
/// `api_key`, which must be set before [`build`](Self::build).
pub struct GeminiClientBuilder {
    /// The Gemini API key for authentication (required).
    ///
    /// Must be set before building. Sent as the `x-goog-api-key` header on
    /// every request.
    api_key: Option<String>,

    /// The base URL for API requests.
    ///
    /// Defaults to `https://generativelanguage.googleapis.com/v1beta`.
    base_url: String,

    /// The default model identifier.
    ///
    /// Can be changed at runtime via [`GeminiClient::set_model`].
    model: String,

    /// Whether to opt into thought summaries from reasoning-capable models.
    ///
    /// When `true`, every request gets
    /// `generationConfig.thinkingConfig.includeThoughts = true`. The Gemini
    /// API rejects `thinkingConfig` on non-reasoning models with
    /// `400 INVALID_ARGUMENT`, so this is `false` by default and the caller
    /// must opt in once they know their model supports thinking.
    include_thoughts: bool,

    /// The client-level thinking-effort default.
    ///
    /// `None` (the default) sends no `thinkingBudget`. When set, every
    /// request carries the level's budget in
    /// `generationConfig.thinkingConfig` (see
    /// [`ThinkingEffort`](crate::structured::ThinkingEffort)'s table).
    /// Read by [`build`](Self::build) and stored on [`GeminiClient`].
    thinking_effort: Option<crate::structured::ThinkingEffort>,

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
}

impl Default for GeminiClientBuilder {
    fn default() -> Self {
        Self {
            api_key: None,
            base_url: DEFAULT_BASE_URL.into(),
            model: DEFAULT_MODEL.into(),
            include_thoughts: false,
            thinking_effort: None,
            http: super::HttpClientConfig::default(),
            #[cfg(feature = "wire-tap")]
            wire_tap: None,
        }
    }
}

impl GeminiClientBuilder {
    /// Set the API key for authentication.
    ///
    /// Required — [`build`](Self::build) returns an error if this is not set.
    /// The key is sent as the `x-goog-api-key` header on every request.
    #[must_use]
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Set the base URL for API requests.
    ///
    /// Defaults to `https://generativelanguage.googleapis.com/v1beta`.
    /// Trailing `/` separators are trimmed, so joined request paths never
    /// contain `//` — a `…/v1/` base behaves identically to `…/v1`.
    /// Override when targeting a proxy or Google AI-compatible endpoint.
    #[must_use]
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into().trim_end_matches('/').to_string();
        self
    }

    /// Set the default model identifier.
    ///
    /// The model string is embedded in the request URL (e.g.
    /// `/models/{model}:generateContent`), unless a per-request
    /// [`RequestOptions::model`](crate::structured::RequestOptions::model)
    /// override names another. Can also be swapped wholesale at runtime
    /// via [`GeminiClient::set_model`].
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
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

    /// Opt into thought summaries from reasoning-capable models.
    ///
    /// When enabled, every request body gets
    /// `generationConfig.thinkingConfig.includeThoughts = true`, which asks
    /// Gemini to surface its reasoning alongside the visible answer. Only
    /// reasoning-capable models (e.g. Gemini 2.5 Pro/Flash, Gemini 3) honor
    /// this — non-reasoning models reject `thinkingConfig` with
    /// `400 INVALID_ARGUMENT`, so this defaults to `false`.
    ///
    /// The response-side parser routes `thought: true` parts to
    /// [`DeltaPart::Thinking`] regardless of this flag — it's purely the
    /// request-side opt-in.
    #[must_use]
    pub fn with_include_thoughts(mut self, enabled: bool) -> Self {
        self.include_thoughts = enabled;
        self
    }

    /// Set the client-level thinking-effort default.
    ///
    /// Every request then carries the level's budget as
    /// `generationConfig.thinkingConfig.thinkingBudget` (per
    /// [`ThinkingEffort`](crate::structured::ThinkingEffort)'s table) —
    /// except the [`None`](crate::structured::ThinkingEffort::None)
    /// rung, the client-wide off, which carries the provider's own
    /// `0` sentinel — switched off only on a model that accepts that
    /// value, so a client pointed at a model with no off level hears
    /// the provider's own error. A per-request
    /// [`RequestOptions::effort`](crate::structured::RequestOptions::effort)
    /// always wins; an unset client default leaves unconfigured requests
    /// byte-identical to prior versions.
    #[must_use]
    pub fn thinking_effort(mut self, effort: crate::structured::ThinkingEffort) -> Self {
        self.thinking_effort = Some(effort);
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
    /// use loopctl::provider::GeminiClient;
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
    ///         let body = br#"{"models":[{"name":"models/gemini-test"}]}"#.to_vec();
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
    /// let client = GeminiClient::builder()
    ///     .with_api_key("gemini-test-key")
    ///     .with_transport(Arc::new(ListingDouble))
    ///     .build()?;
    /// let models = client.list_models().await?;
    /// assert_eq!(models[0].id, "gemini-test");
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
    /// Returns [`ApiError`] if no API key was set.
    pub fn build(self) -> Result<GeminiClient, ApiError> {
        let api_key = self
            .api_key
            .ok_or_else(|| ApiError::auth_invalid_key("API key not provided"))?;
        let transport = self.http.build_transport()?;

        Ok(GeminiClient {
            transport,
            api_key,
            base_url: self.base_url,
            model: std::sync::Mutex::new(self.model),
            include_thoughts: self.include_thoughts,
            thinking_effort: self.thinking_effort,
            rate_limit: super::RateLimitSlot::default(),
            #[cfg(feature = "wire-tap")]
            wire_tap: self.wire_tap,
        })
    }
}

/// Build the JSON request body for the Gemini Generate Content API.
///
/// Unlike OpenAI/Anthropic, Gemini puts the model in the URL, not the
/// request body. Each [`Message`] is serialized via [`convert_message`].
///
/// `generationConfig` is injected only when it has something to carry:
/// `thinkingConfig.includeThoughts = true` when `include_thoughts` is set,
/// `thinkingConfig.thinkingBudget` when an effort level was resolved in,
/// and/or `responseMimeType` + `responseJsonSchema` when `response_format`
/// is set. When none applies, `generationConfig` is omitted entirely.
///
/// Tool-call constraint:
/// - When `response_format` is set, suppresses `tools`; `tool_constraint`
///   is ignored in that case.
/// - Otherwise, when `tool_constraint` is `Strict`, each
///   `functionDeclaration`'s `parameters` is tightened
///   (`additionalProperties: false`, full `required`) via [`convert_tools`].
///   No `toolConfig.functionCallingConfig` is injected — Strict constrains
///   the call's shape, not its selection.
fn build_request_body(
    messages: &[Message],
    system: Option<&str>,
    tools: Option<&[ToolSchema]>,
    response_format: Option<&crate::structured::ResponseFormat>,
    tool_constraint: &ToolConstraint,
    include_thoughts: bool,
    effort: Option<crate::structured::ThinkingEffort>,
) -> Value {
    let (non_system, effective_system) = super::fold_system_messages(messages, system);
    let contents: Vec<Value> = non_system.iter().map(|m| convert_message(m)).collect();

    let mut body = serde_json::json!({ "contents": contents });
    if let Some(obj) = body.as_object_mut() {
        if let Some(sys) = effective_system {
            obj.insert(
                "systemInstruction".into(),
                serde_json::json!({"parts": [{"text": sys}]}),
            );
        }

        if response_format.is_none()
            && let Some(tool_list) = tools.filter(|t| !t.is_empty())
        {
            let strict = matches!(tool_constraint, ToolConstraint::Strict);
            obj.insert(
                "tools".into(),
                serde_json::json!([{"functionDeclarations": convert_tools(tool_list, strict)}]),
            );
        }

        let mut generation_config = serde_json::Map::new();
        let budget = effort.map(gemini_thinking_budget);
        if include_thoughts || budget.is_some() {
            let mut thinking_config = serde_json::Map::new();
            if include_thoughts {
                thinking_config.insert("includeThoughts".into(), Value::Bool(true));
            }
            if let Some(budget) = budget {
                thinking_config.insert("thinkingBudget".into(), serde_json::json!(budget));
            }
            generation_config.insert("thinkingConfig".into(), Value::Object(thinking_config));
        }
        if let Some(rf) = response_format {
            generation_config.insert("responseMimeType".into(), "application/json".into());
            generation_config.insert("responseJsonSchema".into(), rf.schema.clone());
        }
        if !generation_config.is_empty() {
            obj.insert("generationConfig".into(), Value::Object(generation_config));
        }
    }

    body
}

/// The `thinkingConfig.thinkingBudget` value for one effort level.
///
/// The fixed ladder from [`ThinkingEffort`](crate::structured::ThinkingEffort)'s
/// table: `Minimal` budgets `512` tokens, `Low` `1024`, `Medium` `8192`,
/// `High` `16384`, `Xhigh` `20480`, and `Max` `24576`. The `None` level
/// carries the provider's own off sentinel, `0` — the one sentinel
/// value on the ladder; `-1` (dynamic, model-chosen) stays off it, so
/// every other set level names a real budget.
///
/// Whether that sentinel switches thinking off belongs to the serving
/// model, not to the mapping: a model with no off level — Gemini 2.5
/// Pro lists `low`, `medium`, and `high`, so a `0` budget sits below
/// anything it accepts — answers the request with its own error. The
/// budget is sent as mapped whatever model the client names; the ladder
/// never probes the model, so the refusal stays the provider's own and
/// reaches the caller as one.
fn gemini_thinking_budget(effort: crate::structured::ThinkingEffort) -> u32 {
    match effort {
        crate::structured::ThinkingEffort::None => 0,
        crate::structured::ThinkingEffort::Minimal => 512,
        crate::structured::ThinkingEffort::Low => 1024,
        crate::structured::ThinkingEffort::Medium => 8192,
        crate::structured::ThinkingEffort::High => 16384,
        crate::structured::ThinkingEffort::Xhigh => 20480,
        crate::structured::ThinkingEffort::Max => 24576,
    }
}

/// The config error for grammar constraints on the Gemini API.
///
/// Gemini has no grammar-constrained tool decoding, so a requested
/// grammar is rejected loudly instead of silently downgraded to an
/// unconstrained request — a caller asking for structural guarantees
/// must not discover their absence from malformed tool calls downstream.
#[cfg(feature = "grammar")]
fn grammar_unsupported_error() -> ApiError {
    ApiError::config_validation(
        "the Gemini API has no grammar-constrained tool decoding; \
         use ToolConstraint::Strict or an OpenAI-compatible endpoint",
    )
}

/// The error for a `strict` request the Gemini API cannot express.
///
/// Its `responseJsonSchema` has no strict-mode switch, so the request
/// would be silently served non-strict — rejected loudly instead.
fn strict_unsupported_error(provider: &str) -> ApiError {
    ApiError::config_validation(format!(
        "the {provider} API cannot express response_format.strict; the \
         request would be served non-strict — use an OpenAI-compatible \
         endpoint or drop strict"
    ))
}

/// Convert a single framework [`Message`] into the Gemini JSON shape.
///
/// Gemini uses `role: "user"` / `role: "model"` (not "assistant") and
/// a `parts` array for content blocks. A tool result's `is_error` flag
/// is not forwarded: the `functionResponse` payload carries the output
/// text either way, and Gemini has no dedicated error channel for it —
/// a failed call's error text itself conveys the failure to the model.
fn convert_message(m: &Message) -> Value {
    // System messages are folded into the top-level `systemInstruction` field
    // by `build_request_body` before this function is reached, so the `System`
    // pattern below is defensive: if one ever reaches here, route it to `user`
    // so the text renders rather than being dropped silently.
    let role = match m.role {
        Role::User | Role::System => "user",
        Role::Assistant => "model",
    };
    let parts: Vec<Value> = m.parts.iter().filter_map(convert_part).collect();
    serde_json::json!({"role": role, "parts": parts})
}

/// Convert a single [`MessagePart`] into a Gemini part JSON object.
///
/// An image part rides as `inlineData`, the base64 bytes under their MIME
/// type, and a PDF document the same way under `application/pdf` — this
/// wire has no field for a document's title, so the label stays a host-side
/// display name. A `Thinking` part carrying a signature rides back in Gemini's own
/// thought shape — the text, `thought: true`, and the `thoughtSignature`
/// verbatim — booked as `native`, because a signed summary is the
/// continuity token a reasoning model needs returned on the next request.
/// Unsigned thinking is dropped and booked as `skipped` on the reasoning
/// rows, not left unsaid, and so is a part whose only fidelity payload is
/// a redacted blob — this dialect carries no wire shape for one. A part
/// carrying both a signature and a redacted payload — a state no Gemini
/// response builds, reachable only from a foreign history — answers with
/// the signature and drops the redacted blob, booked `native` for what
/// rode: the token this dialect can return is the signature, and a part
/// this shape is already foreign to it (pinned by
/// `a_both_payload_part_answers_with_its_signature_on_gemini`).
/// A provider event is dropped — this wire's own grounding included, since
/// the API asks for none of it back — and stays in the history for the host.
fn convert_part(p: &MessagePart) -> Option<Value> {
    match p {
        MessagePart::Text { text } => Some(serde_json::json!({"text": text})),
        MessagePart::Image { source } => Some(serde_json::json!({
            "inlineData": {"mimeType": source.media_type, "data": source.data}
        })),
        MessagePart::Document {
            source, media_type, ..
        } => Some(serde_json::json!({
            "inlineData": {"mimeType": media_type.as_mime(), "data": source.data}
        })),
        MessagePart::ToolCall {
            id,
            name,
            input,
            signature,
        } => {
            let mut fc = serde_json::Map::new();
            fc.insert("name".to_string(), serde_json::Value::String(name.clone()));
            fc.insert("args".to_string(), input.clone());
            if !id.is_empty() {
                fc.insert("id".to_string(), serde_json::Value::String(id.clone()));
            }
            let mut block = serde_json::Map::new();
            block.insert("functionCall".to_string(), serde_json::Value::Object(fc));
            if let Some(signature) = signature {
                block.insert(
                    "thoughtSignature".to_string(),
                    serde_json::Value::String(signature.clone()),
                );
            }
            Some(serde_json::Value::Object(block))
        }
        MessagePart::ToolResult {
            call_id,
            name,
            output,
            ..
        } => {
            let mut fr = serde_json::Map::new();
            fr.insert("name".to_string(), serde_json::Value::String(name.clone()));
            if !call_id.is_empty() {
                fr.insert("id".to_string(), serde_json::Value::String(call_id.clone()));
            }
            fr.insert(
                "response".to_string(),
                serde_json::json!({"result": output.to_string()}),
            );
            Some(serde_json::json!({"functionResponse": fr}))
        }
        MessagePart::Thinking {
            text,
            signature: Some(signature),
            ..
        } => {
            super::record_reasoning_block("native");
            Some(serde_json::json!({
                "text": text,
                "thought": true,
                "thoughtSignature": signature,
            }))
        }
        MessagePart::Thinking { .. } => {
            super::record_reasoning_block("skipped");
            super::record_reasoning_skip();
            None
        }
        MessagePart::ProviderEvent { .. } => None,
    }
}

/// Spell provider-native tools as Gemini `tools` entries.
///
/// Gemini reads one kind of tool per `tools` entry, under the field named
/// for the tool, and this wire spells one of them: a `google_search`
/// definition becomes `{"googleSearch": {…}}` with the definition's object
/// `config` inside, or an empty object when the config is null. A `name`
/// has no carrier on this wire and is dropped. Any other kind is refused
/// by name — the host asked for a tool this wire cannot spell, and a model
/// that never saw it looks exactly like a model that ignored it — and so is
/// a config that is not an object.
///
/// # Errors
///
/// [`ApiError::config_validation`] naming the kind, for any kind but
/// `google_search` or for a config that is not an object.
fn encode_provider_tools(tools: &[ProviderToolDefinition]) -> Result<Vec<Value>, ApiError> {
    tools
        .iter()
        .map(|tool| {
            if tool.kind != "google_search" {
                return Err(ApiError::config_validation(format!(
                    "the Gemini wire forwards `google_search` provider tools only; `{}` is not carried",
                    tool.kind
                )));
            }
            let config = if tool.config.is_null() {
                serde_json::json!({})
            } else if tool.config.is_object() {
                tool.config.clone()
            } else {
                return Err(ApiError::config_validation(format!(
                    "provider tool `{}` carries a config that is not an object; the Gemini wire sends a config as the tool's own object",
                    tool.kind
                )));
            };
            Ok(serde_json::json!({ "googleSearch": config }))
        })
        .collect()
}

/// Convert framework tool schemas into the Gemini `functionDeclarations`
/// array shape.
///
/// Each [`ToolSchema`] becomes a JSON object with `name`, `description`, and
/// `parameters` — the fields Gemini's function-calling API expects. When
/// `strict` is `true`, each `parameters` is first tightened (recursive
/// `additionalProperties: false` and full `required`) — Gemini has no native
/// per-function strict flag, so the tightening is the structural constraint
/// behind [`ToolConstraint::Strict`].
///
/// When structured output is active (`response_format` set), this function is not
/// called — [`build_request_body`] injects `generationConfig.responseJsonSchema`
/// instead, and `tools` is suppressed.
fn convert_tools(tools: &[ToolSchema], strict: bool) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            let parameters = if strict {
                tighten_json_schema(&t.input_schema)
            } else {
                t.input_schema.clone()
            };
            serde_json::json!({
                "name": t.tool,
                "description": &t.description,
                "parameters": parameters,
            })
        })
        .collect()
}

use super::sse::SseReader;

impl SseReader {
    /// Extract the next SSE `data:` payload as parsed JSON.
    ///
    /// Returns `Ok(None)` at end-of-stream. Every completed frame is handed
    /// to `on_frame` at the blank line that ends it — before the JSON
    /// filter below, so a frame whose data does not parse still reaches
    /// the caller — and a last frame the stream cut off before its blank
    /// line is handed over at the end.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if the underlying HTTP stream fails.
    async fn next_gemini_data(
        &mut self,
        mut on_frame: impl FnMut(&[u8]),
    ) -> Result<Option<Value>, ApiError> {
        loop {
            while let Some(line) = self.take_line()? {
                if line.is_empty() {
                    self.hand_frame_to(&mut on_frame);
                    continue;
                }
                if let Some(data) = super::sse_data_payload(&line) {
                    match serde_json::from_str::<Value>(data) {
                        Ok(json) => return Ok(Some(json)),
                        Err(e) => {
                            tracing::warn!(
                                error = %e,
                                data_len = data.len(),
                                "failed to parse Gemini SSE data, skipping"
                            );
                        }
                    }
                }
            }
            if self.next_chunk().await?.is_none() {
                self.hand_frame_to(&mut on_frame);
                return Ok(None);
            }
        }
    }

    /// Hand the frame in hand to the consumer, when it holds any lines.
    ///
    /// An empty frame — two blank lines in a row, or a stream that ended
    /// on a blank line — is not worth a callback.
    fn hand_frame_to(&mut self, on_frame: &mut impl FnMut(&[u8])) {
        let frame = self.take_frame();
        if !frame.is_empty() {
            on_frame(&frame);
        }
    }
}

/// Whether a content lane (text or thinking) currently has an open part.
///
/// Gemini interleaves regular text parts and reasoning (`thought: true`)
/// parts within a single chunk's `parts[]` array. [`StreamEmitter`] opens a
/// part for each lane with a [`PartStart`](StreamEvent::PartStart) on its
/// first non-empty fragment and closes it with a
/// [`PartStop`](StreamEvent::PartStop) when the lane switches or the stream
/// finishes. The two lanes are mutually exclusive — switching emits a
/// `PartStop` for the active lane first — so this enum tracks each lane's
/// open/closed state without a bare `bool`.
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
    /// [`extract_finish_reason`](StreamEmitter::extract_finish_reason) or a
    /// lane switch emits the matching
    /// [`PartStop`](StreamEvent::PartStop).
    Open,
}

/// How far the stream has progressed through its terminal sequence.
///
/// A Gemini stream terminates in two steps: a `finishReason` chunk (the
/// provider's terminal signal, processed by
/// [`extract_finish_reason`](StreamEmitter::extract_finish_reason)) and
/// then the [`MessageStop`](StreamEvent::MessageStop) that
/// [`finish`](StreamEmitter::finish) emits for it at stream end. A
/// stream that ends without a `finishReason` gets no `MessageStop` —
/// its absence is the truncation signal the handler acts on. Once both
/// steps are done the stage is [`Terminal`](Self::Terminal) and all
/// later terminal work is a no-op.
#[derive(Default)]
enum TerminalStage {
    /// No `finishReason` has been seen.
    ///
    /// The default state at the start of a stream.
    #[default]
    Pending,

    /// A `finishReason` chunk has been fully processed.
    ///
    /// Subsequent `finishReason` chunks (e.g. from proxies that re-emit)
    /// are no-ops.
    FinishReasonSeen,

    /// The `MessageStop` for a seen `finishReason` has been emitted.
    ///
    /// The only state from which no further terminal work is possible.
    Terminal,
}

/// Stateful translator that converts Gemini SSE chunks into
/// [`StreamEvent`]s.
///
/// Gemini's SSE format is simpler than Anthropic's: each `data:` line
/// is a complete JSON object with `candidates[0].content.parts[]` for
/// text/function-call data and `candidates[0].finishReason` for the
/// stop reason. Reasoning models (Gemini 2.5+) interleave thought parts
/// with regular parts in the same `parts[]` array, flagged by a
/// `thought: true` boolean on each thought part.
#[derive(Default)]
struct StreamEmitter {
    /// Whether [`StreamEvent::MessageStart`] has been emitted for the
    /// current stream.
    ///
    /// Gemini does not send a dedicated message-start event; the emitter
    /// synthesizes one on the first chunk (with empty `id` and `model`,
    /// since Gemini's streaming chunks don't carry them) and treats later
    /// chunks as content only.
    started: bool,

    /// The latest non-empty `usageMetadata` seen on any chunk.
    ///
    /// Gemini reports cumulative usage on every chunk, but the terminal
    /// `finishReason` chunk does not always carry it (proxies and
    /// gateways frequently split them). Latching the latest report lets
    /// the terminal [`MessageDelta`](StreamEvent::MessageDelta) attach
    /// usage even when the two arrive on different chunks.
    pending_usage: Option<Usage>,

    /// Whether the text content part is currently open.
    ///
    /// The emitter opens a text part with [`StreamEvent::PartStart`] on the
    /// first non-empty text fragment and tracks the open state so
    /// [`extract_finish_reason`](Self::extract_finish_reason) emits exactly
    /// one [`StreamEvent::PartStop`] to close it.
    text: PartLane,

    /// Whether the reasoning (thinking) content part is currently open.
    ///
    /// Reasoning models flag thought parts with `thought: true`. The emitter
    /// opens a thinking part on the first non-empty thought fragment and
    /// closes it in [`extract_finish_reason`](Self::extract_finish_reason),
    /// symmetric to the text lane.
    thinking: PartLane,

    /// Next tool-call index for multiple function calls in one response.
    ///
    /// Gemini can emit several `functionCall` parts in a single chunk.
    /// Each gets its own `PartStart` at an incrementing index so the
    /// accumulator can distinguish them.
    next_tool_index: usize,

    /// How far the stream has progressed through its terminal sequence.
    ///
    /// Tracks the terminal sequence — `finishReason` processing (by
    /// [`extract_finish_reason`](Self::extract_finish_reason)), then the
    /// [`StreamEvent::MessageStop`] emission for it (by
    /// [`finish`](Self::finish)) — as a single field.
    terminal: TerminalStage,

    /// A terminal error carried by a top-level `/error` chunk, if any.
    ///
    /// Gemini reports mid-stream failures as SSE chunks whose JSON carries
    /// an `error` object instead of candidates. Recorded here so
    /// [`finish`](Self::finish) terminates the stream with the error
    /// instead of completing it — without it, a consumer could not
    /// distinguish an errored stream from a truncated one. First error
    /// wins; later ones are ignored.
    error: Option<ApiError>,

    /// Buffered [`StreamEvent`]s waiting to be yielded to the consumer.
    ///
    /// All event-producing methods push onto this queue via
    /// [`push`](Self::push); the stream loop reads them back through
    /// [`drain`](Self::drain) after each chunk so events are yielded
    /// promptly rather than buffered until stream end.
    pending: Vec<StreamEvent>,
}

impl StreamEmitter {
    /// Process a single Gemini SSE JSON chunk into stream events.
    ///
    /// On the first call, emits [`MessageStart`](StreamEvent::MessageStart).
    /// Then delegates to the three extractors: [`extract_text`](Self::extract_text)
    /// for text deltas, [`extract_function_call`](Self::extract_function_call)
    /// for tool calls, and [`extract_finish_reason`](Self::extract_finish_reason)
    /// for the terminal stop signal. Events accumulate in the internal queue
    /// until [`drain`](Self::drain) is called. A chunk carrying a top-level
    /// `/error` object produces no events — it records the terminal error
    /// that [`finish`](Self::finish) surfaces. A parts payload arriving
    /// after the `finishReason` is dropped whole: a re-emitting proxy
    /// speaking past the provider's terminal signal would open lanes
    /// nothing after the terminal closes, so its content — a signature
    /// included — would vanish at build with no signal; the stream ends
    /// where the provider said it ended.
    fn process_chunk(&mut self, json: &Value) {
        if json.get("error").is_some() {
            self.record_error(json);
            return;
        }
        if !self.started {
            self.started = true;
            self.push(StreamEvent::MessageStart(MessageStart {
                message: MessageMetadata {
                    id: String::new(),
                    role: "assistant".into(),
                    model: String::new(),
                },
            }));
        }

        self.note_usage(json);
        if matches!(self.terminal, TerminalStage::Pending) {
            self.extract_parts_with_tools(json);
            self.extract_grounding(json);
        }
        self.extract_finish_reason(json);
    }

    /// Forward a chunk's `groundingMetadata` as one whole provider event.
    ///
    /// Gemini reports the grounding of a Google Search turn on the candidate
    /// of a chunk, beside or after the text it grounds, and a turn normally
    /// carries exactly one object, on its last chunk. Each object is
    /// forwarded whole, as a `ProviderEvent` part at the next tool index,
    /// the moment its chunk arrives — after the text and thinking lanes are
    /// closed, so the event follows the text in the history and the
    /// accumulator flushes it on its own index. The contract is one part per
    /// chunk that carries a grounding object: a stream that sent two gets
    /// two parts, the count the history holds matching the objects the wire
    /// sent, while a non-streaming answer carries the one object its
    /// candidate names. Nothing accumulates and nothing reopens.
    fn extract_grounding(&mut self, json: &Value) {
        let Some(grounding) = json
            .pointer("/candidates/0/groundingMetadata")
            .filter(|grounding| grounding.is_object())
        else {
            return;
        };
        if matches!(self.thinking, PartLane::Open) {
            self.thinking = PartLane::Closed;
            self.push(StreamEvent::PartStop {
                index: Some(THINKING_PART_INDEX),
            });
        }
        if matches!(self.text, PartLane::Open) {
            self.text = PartLane::Closed;
            self.push(StreamEvent::PartStop {
                index: Some(TEXT_PART_INDEX),
            });
        }
        let index = self.next_tool_index;
        self.next_tool_index = self.next_tool_index.saturating_add(1);
        self.push(StreamEvent::PartStart(PartStart {
            index,
            part: Some(MessagePart::provider_event(
                "gemini",
                "grounding_metadata",
                grounding.clone(),
            )),
        }));
        self.push(StreamEvent::PartStop { index: Some(index) });
    }

    /// Latch the chunk's `usageMetadata` when it carries a non-empty one.
    ///
    /// Base counts follow the latest non-empty report — Gemini's reports
    /// are cumulative, so the newest carries the full totals. The detail
    /// fields max-merge into the latch instead:
    /// `cachedContentTokenCount` and `thoughtsTokenCount` are optional
    /// on the wire, and a final report that omits one must not zero a
    /// share an earlier report already claimed. The reasoning share
    /// rides the output total at its high-water mark — a report that
    /// omits `thoughtsTokenCount` still folds the latched share into
    /// candidates, so `reasoning_tokens` stays inside `output_tokens`.
    /// Counts above `u32::MAX` saturate rather than read as zero.
    fn note_usage(&mut self, json: &Value) {
        let input = json
            .pointer("/usageMetadata/promptTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cached = json
            .pointer("/usageMetadata/cachedContentTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let output = json
            .pointer("/usageMetadata/candidatesTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let thoughts = json
            .pointer("/usageMetadata/thoughtsTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let latched = self.pending_usage.unwrap_or_default();
        let reasoning = u32::try_from(thoughts)
            .unwrap_or(u32::MAX)
            .max(latched.reasoning_tokens);
        if input > 0 || output > 0 || thoughts > 0 {
            let total_output = output.saturating_add(u64::from(reasoning));
            self.pending_usage = Some(
                Usage::new(
                    u32::try_from(input).unwrap_or(u32::MAX),
                    u32::try_from(total_output).unwrap_or(u32::MAX),
                )
                .with_cached_input(
                    u32::try_from(cached)
                        .unwrap_or(u32::MAX)
                        .max(latched.cached_input_tokens),
                )
                .with_reasoning(reasoning),
            );
        }
    }

    /// Record the terminal error from a top-level `/error` chunk.
    ///
    /// Reads `/error/status`, `/error/code`, and `/error/message`
    /// (Gemini's error payload, e.g. `"UNAVAILABLE"` / `"The model is
    /// overloaded"`). Rate-limit family failures (HTTP codes 429/503/529
    /// or statuses `RESOURCE_EXHAUSTED`/`UNAVAILABLE`) become
    /// [`ApiError::RateLimit`] so the stream handler's rate-limit ladder
    /// — with its backoff and `Retry-After` handling — owns the
    /// response, mirroring the status-based classification of
    /// non-streaming requests. Everything else stays an
    /// [`ApiError::api`] recording. Missing fields fall back to generic
    /// wording so a malformed payload still terminates with an error
    /// rather than being dropped. The first error wins; later ones are
    /// ignored.
    fn record_error(&mut self, json: &Value) {
        if self.error.is_some() {
            return;
        }
        let status = json
            .pointer("/error/status")
            .and_then(Value::as_str)
            .unwrap_or("error");
        let message = json
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("stream failed");
        let code = json.pointer("/error/code").and_then(Value::as_u64);
        let detail = format!("{status}: {message}");
        let rate_limited = code.is_some_and(|code| code == 429 || code == 503 || code == 529)
            || matches!(status, "RESOURCE_EXHAUSTED" | "UNAVAILABLE");
        self.error = Some(if rate_limited {
            ApiError::RateLimit {
                retry_after: None,
                message: detail,
                meta: None,
            }
        } else {
            ApiError::api(detail)
        });
    }

    /// Extract text, thought, and tool-call parts from the chunk, preserving
    /// the original `content.parts` order.
    ///
    /// Gemini can interleave text, thought (`thought: true`), and
    /// `functionCall` parts within a single chunk. This method walks the
    /// parts array in order and routes each to its lane, closing the
    /// previous lane first when switching — at most one content lane is
    /// ever open, so a lane left open behind a switch could share its
    /// part index with a later tool call and make closing ambiguous.
    /// The thinking lane is bounded by the signals that terminate a
    /// logical thought, symmetric with how the text lane treats the
    /// same wire: a signature-bearing delta closes its part (the
    /// signature is Google's documented terminator, delivered on the
    /// last delta of a thought), a second thought part *within one
    /// chunk's* `parts[]` array opens a new part (the assembled response
    /// lists each as its own part), and a lane switch closes whatever is
    /// open — while unsigned thought fragments arriving across chunks
    /// concatenate into the open part, exactly as consecutive text
    /// fragments across chunks concatenate into one text part. A split
    /// on every chunk boundary would shatter a single thought the model
    /// streamed incrementally, replaying a truncated fragment under a
    /// signature computed over the whole summary.
    fn extract_parts_with_tools(&mut self, json: &Value) {
        let Some(parts) = json
            .pointer("/candidates/0/content/parts")
            .and_then(Value::as_array)
        else {
            return;
        };

        let mut thought_in_chunk = false;
        for part in parts {
            if part.get("functionCall").is_some() {
                self.handle_function_call(part);
                continue;
            }

            let text = part.get("text").and_then(Value::as_str);
            let signature = part.get("thoughtSignature").and_then(Value::as_str);
            let is_thought = part
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            if is_thought {
                let text = text.unwrap_or("");
                if text.is_empty() && signature.is_none() {
                    continue;
                }
                if matches!(self.text, PartLane::Open) {
                    self.text = PartLane::Closed;
                    self.push(StreamEvent::PartStop {
                        index: Some(TEXT_PART_INDEX),
                    });
                }
                if matches!(self.thinking, PartLane::Open) && thought_in_chunk {
                    self.thinking = PartLane::Closed;
                    self.push(StreamEvent::PartStop {
                        index: Some(THINKING_PART_INDEX),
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
                        signature: signature.map(str::to_string),
                        redacted: None,
                    },
                }));
                if signature.is_some() {
                    self.thinking = PartLane::Closed;
                    self.push(StreamEvent::PartStop {
                        index: Some(THINKING_PART_INDEX),
                    });
                }
                thought_in_chunk = true;
            } else {
                thought_in_chunk = false;
                if let Some(signature) = signature {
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
                    self.thinking = PartLane::Open;
                    self.push(StreamEvent::PartStart(PartStart {
                        index: THINKING_PART_INDEX,
                        part: None,
                    }));
                    self.push(StreamEvent::IndexedDelta(IndexedDelta {
                        index: THINKING_PART_INDEX,
                        delta: DeltaPart::Thinking {
                            text: String::new(),
                            signature: Some(signature.to_string()),
                            redacted: None,
                        },
                    }));
                    self.thinking = PartLane::Closed;
                    self.push(StreamEvent::PartStop {
                        index: Some(THINKING_PART_INDEX),
                    });
                }
                let Some(text) = text else {
                    continue;
                };
                if text.is_empty() {
                    continue;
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
        }
    }

    /// Handle a single `functionCall` part, emitting `PartStart`,
    /// `InputJson`, and `PartStop`.
    ///
    /// Called inline from [`extract_parts_with_tools`] so tool calls appear
    /// at their original position relative to text/thought parts. Each call
    /// gets its own incrementing index, and its `args` are normalized by
    /// [`normalize_function_args`] — the `PartStart` input and the emitted
    /// `InputJson` delta both carry the normalized object. A
    /// `thoughtSignature` riding the part is latched onto the emitted
    /// `ToolCall` — Google documents the signature as metadata that can
    /// attach to any part, and the function-call part is the documented
    /// carrier for reasoning continuity across a tool turn.
    fn handle_function_call(&mut self, part: &Value) {
        let Some(func_call) = part.get("functionCall") else {
            return;
        };
        let id = func_call
            .pointer("/id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let name = func_call
            .pointer("/name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let signature = part
            .get("thoughtSignature")
            .and_then(Value::as_str)
            .map(str::to_string);
        let args = normalize_function_args(func_call);
        let args_str = serde_json::to_string(&args).unwrap_or_default();

        if matches!(self.thinking, PartLane::Open) {
            self.thinking = PartLane::Closed;
            self.push(StreamEvent::PartStop {
                index: Some(THINKING_PART_INDEX),
            });
        }
        if matches!(self.text, PartLane::Open) {
            self.text = PartLane::Closed;
            self.push(StreamEvent::PartStop {
                index: Some(TEXT_PART_INDEX),
            });
        }

        let idx = self.next_tool_index;
        self.next_tool_index = self.next_tool_index.saturating_add(1);

        self.push(StreamEvent::PartStart(PartStart {
            index: idx,
            part: Some(MessagePart::ToolCall {
                id,
                name,
                input: args,
                signature,
            }),
        }));
        self.push(StreamEvent::IndexedDelta(IndexedDelta {
            index: idx,
            delta: DeltaPart::InputJson {
                partial_json: args_str,
            },
        }));
        self.push(StreamEvent::PartStop { index: Some(idx) });
    }

    /// Extract the finish reason from the chunk and emit stop events.
    ///
    /// Reads `candidates[0].finishReason` (e.g. `"STOP"`, `"MAX_TOKENS"`).
    /// When present, closes any open thinking part and text part with
    /// [`PartStop`](StreamEvent::PartStop), then emits a
    /// [`MessageDelta`](StreamEvent::MessageDelta) carrying the mapped
    /// [`StreamStopReason`]. No-op on a second `finishReason` chunk (the
    /// `terminal` stage guards against proxies/gateways that re-emit).
    fn extract_finish_reason(&mut self, json: &Value) {
        if matches!(
            self.terminal,
            TerminalStage::FinishReasonSeen | TerminalStage::Terminal
        ) {
            return;
        }
        let Some(reason) = json
            .pointer("/candidates/0/finishReason")
            .and_then(Value::as_str)
        else {
            return;
        };
        self.terminal = TerminalStage::FinishReasonSeen;
        let stop = match reason {
            "MAX_TOKENS" => StreamStopReason::MaxTokens,
            _ => StreamStopReason::EndTurn,
        };

        if matches!(self.thinking, PartLane::Open) {
            self.thinking = PartLane::Closed;
            self.push(StreamEvent::PartStop {
                index: Some(THINKING_PART_INDEX),
            });
        }

        if matches!(self.text, PartLane::Open) {
            self.text = PartLane::Closed;
            self.push(StreamEvent::PartStop {
                index: Some(TEXT_PART_INDEX),
            });
        }

        let usage = self.pending_usage.take();

        self.push(StreamEvent::MessageDelta(MessageDelta {
            delta: MessageDeltaPayload {
                stop_reason: Some(stop.to_api_str().into()),
            },
            usage,
        }));
    }

    /// Drain all pending events from the internal queue.
    ///
    /// Returns the accumulated [`StreamEvent`]s and clears the queue.
    /// Called by the stream loop after each chunk is processed, so events
    /// are yielded to the consumer promptly rather than buffered until the
    /// end of the stream.
    fn drain(&mut self) -> Vec<StreamEvent> {
        std::mem::take(&mut self.pending)
    }

    /// Finalize the stream, emitting the terminal
    /// [`MessageStop`](StreamEvent::MessageStop) if one was started.
    ///
    /// When an error chunk was recorded, terminates with that error and
    /// emits nothing further — no synthetic `MessageStop`, so the failure
    /// cannot masquerade as a clean stop. Otherwise drains any remaining
    /// pending events and appends the stop **only when a `finishReason`
    /// was seen**: Gemini's terminal signal is the `finishReason` chunk,
    /// and a stream that ends without one is truncated — the absence of
    /// the stop is what tells the handler so. Safe to call exactly once
    /// at the end of the stream; subsequent calls return an empty vec
    /// (the `terminal` stage guards against double-stop).
    ///
    /// # Errors
    ///
    /// Returns the recorded terminal error, if a top-level error chunk
    /// arrived during the stream.
    fn finish(&mut self) -> Result<Vec<StreamEvent>, ApiError> {
        if let Some(err) = self.error.take() {
            return Err(err);
        }
        let mut out = self.drain();
        let stop_pending = matches!(self.terminal, TerminalStage::FinishReasonSeen);
        if self.started && stop_pending {
            self.terminal = TerminalStage::Terminal;
            out.push(StreamEvent::MessageStop);
        }
        Ok(out)
    }

    /// Whether a terminal error chunk has been recorded.
    ///
    /// The stream loop checks this after each chunk to stop reading —
    /// Gemini may hold the errored connection open, and waiting for its
    /// EOF would delay the error the emitter already knows about.
    fn error_recorded(&self) -> bool {
        self.error.is_some()
    }

    /// Push an event onto the internal pending queue.
    ///
    /// Events are held until [`drain`](Self::drain) is called. This is the
    /// single write point — all extractors (`extract_text`,
    /// `extract_function_call`, `extract_finish_reason`) and the lifecycle
    /// methods (`process_chunk`, `finish`) funnel through here.
    fn push(&mut self, ev: StreamEvent) {
        self.pending.push(ev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{Message, MessagePart, Role, ToolContent};

    #[tokio::test]
    async fn strict_response_format_is_rejected_loudly() {
        use crate::structured::{RequestOptions, ResponseFormat};
        let client = GeminiClient::builder()
            .with_api_key("k")
            .with_base_url("http://localhost:1".to_string())
            .build()
            .unwrap();
        let rf = ResponseFormat {
            name: "out".to_string(),
            schema: serde_json::json!({"type": "object"}),
            strict: true,
        };
        let err = client
            .create_message_with_options(
                &crate::api::StreamRequest::new(vec![]),
                RequestOptions::default().with_response_format(rf),
            )
            .await
            .expect_err("strict must fail fast, not be silently dropped");
        assert!(
            err.to_string().contains("strict"),
            "the error names the dropped field: {err}"
        );
        assert_eq!(
            err.code(),
            crate::api::error::ErrorCode::ConfigValidationError,
            "a semantic capability rejection classifies as a validation \
             failure, not a parse error"
        );
    }

    #[test]
    fn an_error_after_an_open_lane_keeps_the_closed_signed_part_and_drops_the_rest() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "settled", "thought": true, "thoughtSignature": "sig-1"}]}
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "unfinished ", "thought": true}]}
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "error": {"code": 503, "message": "overloaded"}
        }));
        let events = em.drain();
        let mut acc = crate::stream::StreamAccumulator::new();
        for ev in &events {
            acc.process(ev).unwrap();
        }
        let built = acc.build();
        assert!(
            !events.iter().any(|e| matches!(e, StreamEvent::MessageStop)),
            "an errored stream never reaches its terminal pair — truncation, \
             not synthetic completion: {events:?}"
        );
        match built.parts.first() {
            Some(MessagePart::Thinking {
                text, signature, ..
            }) => {
                assert_eq!(text, "settled");
                assert_eq!(
                    signature.as_deref(),
                    Some("sig-1"),
                    "the closed signed part survives the truncation"
                );
            }
            other => panic!("expected the settled signed part, got {other:?}"),
        }
        assert_eq!(
            built.parts.len(),
            1,
            "the open unsigned fragment drops with the truncation — no synthetic close"
        );
    }

    #[test]
    fn an_abandoned_signed_lane_drops_at_build() {
        let mut acc = crate::stream::StreamAccumulator::new();
        acc.process(&StreamEvent::PartStart(PartStart {
            index: 1,
            part: None,
        }))
        .unwrap();
        acc.process(&StreamEvent::IndexedDelta(IndexedDelta {
            index: 1,
            delta: DeltaPart::Thinking {
                text: String::new(),
                signature: Some("sig-lost".to_string()),
                redacted: None,
            },
        }))
        .unwrap();
        acc.process(&StreamEvent::MessageStop).unwrap();
        assert!(
            acc.build().parts.is_empty(),
            "a lane never closed is dropped however it was filled — build flushes \
             completed parts only, and MessageStop closes nothing"
        );
    }

    #[test]
    fn parts_after_the_finish_reason_are_dropped_whole() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "final"}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 7}
        }));
        em.drain();
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {"parts": [
                    {"text": "late"},
                    {"thoughtSignature": "sig-late"}
                ]}
            }]
        }));
        let late = em.drain();
        assert!(
            late.is_empty(),
            "a parts payload after the terminal signal opens lanes nothing \
             would close — its signature would vanish at build with no signal, \
             so the chunk is dropped whole: {late:?}"
        );
    }

    #[test]
    fn gemini_terminal_stage_starts_pending() {
        let em = StreamEmitter::default();
        assert!(
            matches!(em.terminal, TerminalStage::Pending),
            "terminal stage must start pending"
        );
        assert!(
            matches!(em.text, PartLane::Closed) && matches!(em.thinking, PartLane::Closed),
            "both content lanes must start closed"
        );
    }

    #[test]
    fn request_body_user_text() {
        let msgs = vec![Message::user("hello")];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);

        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 1);
        assert_eq!(contents[0]["role"], "user");
        let parts = contents[0]["parts"].as_array().unwrap();
        assert_eq!(parts[0]["text"], "hello");
    }

    #[test]
    fn request_body_includes_system_instruction() {
        let msgs = vec![Message::user("hi")];
        let body = build_request_body(
            &msgs,
            Some("be brief"),
            None,
            None,
            &ToolConstraint::None,
            false,
            None,
        );

        let sys = &body["systemInstruction"];
        assert!(sys.is_object());
        assert_eq!(sys["parts"][0]["text"], "be brief");
    }

    #[test]
    fn request_body_no_system_instruction_when_none() {
        let msgs = vec![Message::user("hi")];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);
        assert!(body.get("systemInstruction").is_none());
    }

    #[test]
    fn request_body_assistant_maps_to_model_role() {
        let msgs = vec![Message::new(
            Role::Assistant,
            vec![MessagePart::text("hello")],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);
        assert_eq!(body["contents"][0]["role"], "model");
    }

    #[test]
    fn request_body_user_role() {
        let msgs = vec![Message::user("hi")];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);
        assert_eq!(body["contents"][0]["role"], "user");
    }

    #[test]
    fn request_body_assistant_tool_call() {
        let msgs = vec![Message::new(
            Role::Assistant,
            vec![MessagePart::ToolCall {
                id: "call_1".into(),
                name: "echo".into(),
                input: serde_json::json!({"msg": "hi"}),
                signature: None,
            }],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);

        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts[0]["functionCall"]["name"], "echo");
        assert_eq!(parts[0]["functionCall"]["id"], "call_1");
        assert_eq!(parts[0]["functionCall"]["args"]["msg"], "hi");
    }

    #[test]
    fn request_body_tool_result() {
        let msgs = vec![Message::new(
            Role::User,
            vec![MessagePart::ToolResult {
                call_id: "call_1".into(),
                name: "echo".into(),
                output: ToolContent::from_string("result text"),
                is_error: None,
                retention: None,
            }],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);

        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts[0]["functionResponse"]["name"], "echo");
        assert_eq!(parts[0]["functionResponse"]["id"], "call_1");
        assert_eq!(
            parts[0]["functionResponse"]["response"]["result"],
            "result text"
        );
    }

    #[test]
    fn request_body_function_response_includes_name_and_id() {
        let msgs = vec![Message::new(
            Role::User,
            vec![MessagePart::ToolResult {
                call_id: "fc_99".into(),
                name: "search".into(),
                output: ToolContent::from_string("results here"),
                is_error: None,
                retention: None,
            }],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);

        let fr = &body["contents"][0]["parts"][0]["functionResponse"];
        assert_eq!(fr["name"], "search");
        assert_eq!(fr["id"], "fc_99");
        assert_eq!(fr["response"]["result"], "results here");
    }

    #[test]
    fn request_body_function_response_omits_id_when_empty() {
        let msgs = vec![Message::new(
            Role::User,
            vec![MessagePart::ToolResult {
                call_id: String::new(),
                name: "search".into(),
                output: ToolContent::from_string("ok"),
                is_error: None,
                retention: None,
            }],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);

        let fr = &body["contents"][0]["parts"][0]["functionResponse"];
        assert_eq!(fr["name"], "search");
        assert!(
            fr.get("id").is_none(),
            "id should be omitted when call_id is empty"
        );
    }

    #[test]
    fn request_body_function_call_omits_id_when_empty() {
        let msgs = vec![Message::new(
            Role::Assistant,
            vec![MessagePart::tool_call("", "search", serde_json::json!({}))],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);

        let fc = &body["contents"][0]["parts"][0]["functionCall"];
        assert_eq!(fc["name"], "search");
        assert!(
            fc.get("id").is_none(),
            "id should be omitted when tool-call id is empty"
        );
    }

    #[test]
    fn request_body_includes_tools() {
        let msgs = vec![Message::user("hi")];
        let tools = vec![ToolSchema {
            tool: "search".into(),
            description: "Search the web".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }];
        let body = build_request_body(
            &msgs,
            None,
            Some(&tools),
            None,
            &ToolConstraint::None,
            false,
            None,
        );

        let tools_arr = body["tools"].as_array().unwrap();
        assert_eq!(tools_arr.len(), 1);
        let decls = tools_arr[0]["functionDeclarations"].as_array().unwrap();
        assert_eq!(decls[0]["name"], "search");
        assert_eq!(decls[0]["description"], "Search the web");
        assert_eq!(decls[0]["parameters"]["type"], "object");
    }

    #[test]
    fn request_body_no_tools_when_none() {
        let msgs = vec![Message::user("hi")];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);
        assert!(body.get("tools").is_none());
    }

    #[test]
    fn request_body_multiple_messages() {
        let msgs = vec![
            Message::user("hello"),
            Message::new(Role::Assistant, vec![MessagePart::text("hi")]),
            Message::user("bye"),
        ];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);

        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[2]["role"], "user");
    }

    #[test]
    fn convert_tools_shape() {
        let tools = vec![ToolSchema {
            tool: "calc".into(),
            description: "Calculate".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }];
        let out = convert_tools(&tools, false);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["name"], "calc");
        assert_eq!(out[0]["description"], "Calculate");
    }

    #[test]
    fn convert_message_text_only() {
        let m = Message::user("hello");
        let v = convert_message(&m);
        assert_eq!(v["role"], "user");
        assert_eq!(v["parts"][0]["text"], "hello");
    }

    #[test]
    fn convert_message_assistant_role() {
        let m = Message::new(Role::Assistant, vec![MessagePart::text("hi")]);
        let v = convert_message(&m);
        assert_eq!(v["role"], "model");
    }

    #[test]
    fn convert_message_carries_images_as_inline_data_in_part_order() {
        let m = Message::new(
            Role::User,
            vec![
                MessagePart::text("look"),
                MessagePart::Image {
                    source: crate::message::ImageSource::new_base64("image/png", "iVBORw0KGgo="),
                },
                MessagePart::text("then this"),
            ],
        );
        let v = convert_message(&m);
        let parts = v["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 3, "text, image, text — nothing dropped");
        assert_eq!(parts[0]["text"], "look");
        assert_eq!(parts[1]["inlineData"]["mimeType"], "image/png");
        assert_eq!(parts[1]["inlineData"]["data"], "iVBORw0KGgo=");
        assert_eq!(parts[2]["text"], "then this");
    }

    #[test]
    fn builder_requires_api_key() {
        let result = GeminiClient::builder().build();
        assert!(result.is_err());
    }

    #[test]
    fn builder_succeeds_with_key() {
        let client = GeminiClient::builder()
            .with_api_key("test-key")
            .build()
            .unwrap();
        assert_eq!(client.model(), DEFAULT_MODEL);
    }

    #[test]
    fn builder_custom_model() {
        let client = GeminiClient::builder()
            .with_api_key("test-key")
            .with_model("gemini-1.5-pro")
            .build()
            .unwrap();
        assert_eq!(client.model(), "gemini-1.5-pro");
    }

    #[test]
    fn builder_custom_base_url() {
        let client = GeminiClient::builder()
            .with_api_key("test-key")
            .with_base_url("https://custom.example.com")
            .with_model("gemini-pro")
            .build()
            .unwrap();
        assert_eq!(client.model(), "gemini-pro");
    }

    #[test]
    fn stream_url_does_not_expose_api_key() {
        let client = GeminiClient::builder()
            .with_api_key("secret-key-123")
            .build()
            .unwrap();
        let url = client.stream_url_for_model("gemini-2.0-flash");
        assert!(
            !url.contains("secret-key-123"),
            "API key must not appear in stream URL: {url}"
        );
        assert!(
            !url.contains("key="),
            "URL must not have key= query param: {url}"
        );
    }

    #[test]
    fn generate_url_does_not_expose_api_key() {
        let client = GeminiClient::builder()
            .with_api_key("secret-key-456")
            .build()
            .unwrap();
        let url = client.generate_url();
        assert!(
            !url.contains("secret-key-456"),
            "API key must not appear in generate URL: {url}"
        );
        assert!(
            !url.contains("key="),
            "URL must not have key= query param: {url}"
        );
    }

    #[test]
    fn emitter_first_chunk_emits_message_start() {
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "hi"}]}}]
        }));
        let events = em.drain();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::MessageStart(_)))
        );
    }

    #[test]
    fn emitter_text_delta() {
        let mut em = StreamEmitter::default();
        em.started = true; // skip MessageStart
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "world"}]}}]
        }));
        let events = em.drain();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::IndexedDelta(_)))
        );
    }

    #[test]
    fn emitter_empty_text_ignored() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": ""}]}}]
        }));
        let events = em.drain();
        // Only MessageStart would be here, but we set started=true so
        // no events at all for empty text.
        assert!(
            events
                .iter()
                .all(|e| !matches!(e, StreamEvent::IndexedDelta(_)))
        );
    }

    #[test]
    fn emitter_function_call() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"functionCall": {"name": "search", "args": {"q": "rust"}}}]}}]
        }));
        let events = em.drain();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::PartStart(_)))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::IndexedDelta(_)))
        );
    }

    #[test]
    fn emitter_function_call_includes_id() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"functionCall": {"id": "fc_7", "name": "search", "args": {"q": "rust"}}}]}}]
        }));
        let events = em.drain();
        let start = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::PartStart(ps) => Some(ps),
                _ => None,
            })
            .expect("PartStart");
        match &start.part {
            Some(MessagePart::ToolCall { id, name, .. }) => {
                assert_eq!(id, "fc_7");
                assert_eq!(name, "search");
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn emitter_function_call_without_id_defaults_to_empty() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"functionCall": {"name": "search", "args": {}}}]}}]
        }));
        let events = em.drain();
        let start = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::PartStart(ps) => Some(ps),
                _ => None,
            })
            .expect("PartStart");
        match &start.part {
            Some(MessagePart::ToolCall { id, .. }) => assert_eq!(id, ""),
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn emitter_thought_part_routes_to_thinking_variant() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "reasoning here",
                        "thought": true
                    }]
                }
            }]
        }));
        let events = em.drain();
        let delta = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::IndexedDelta(d) => Some(d.clone()),
                _ => None,
            })
            .expect("expected at least one IndexedDelta");
        assert!(
            matches!(delta.delta, DeltaPart::Thinking { .. }),
            "thought:true part must route to Thinking, got {:?}",
            delta.delta
        );
        if let DeltaPart::Thinking { text, .. } = delta.delta {
            assert_eq!(text, "reasoning here");
        }
    }

    #[test]
    fn emitter_thought_part_emits_part_start_at_thinking_index() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "hmm",
                        "thought": true
                    }]
                }
            }]
        }));
        let events = em.drain();
        let start = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::PartStart(p) => Some(p.clone()),
                _ => None,
            })
            .expect("expected a PartStart for the thinking lane");
        assert_eq!(
            start.index, THINKING_PART_INDEX,
            "thought part must open at the thinking index"
        );
    }

    #[test]
    fn emitter_thought_part_does_not_open_text_lane() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "private reasoning",
                        "thought": true
                    }]
                }
            }]
        }));
        let events = em.drain();
        // No DeltaPart::Text event must appear for a thought:true part.
        assert!(
            !events.iter().any(|e| matches!(
                e,
                StreamEvent::IndexedDelta(IndexedDelta {
                    delta: DeltaPart::Text { .. },
                    ..
                })
            )),
            "thought:true part must not produce a Text delta"
        );
    }

    #[test]
    fn emitter_thought_signature_rides_the_thinking_lane() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "step 1",
                        "thought": true,
                        "thoughtSignature": "c2lnbmF0dXJl"
                    }]
                }
            }]
        }));
        let events = em.drain();
        let delta = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::IndexedDelta(d) => Some(d.clone()),
                _ => None,
            })
            .expect("expected at least one IndexedDelta");
        match delta.delta {
            DeltaPart::Thinking {
                text,
                signature,
                redacted,
            } => {
                assert_eq!(text, "step 1");
                assert_eq!(signature.as_deref(), Some("c2lnbmF0dXJl"));
                assert!(redacted.is_none());
            }
            other => panic!("expected a Thinking delta, got {other:?}"),
        }
    }

    #[test]
    fn a_signature_only_thought_part_still_opens_the_lane() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "thought": true,
                        "thoughtSignature": "c2lnbmF0dXJl"
                    }]
                }
            }]
        }));
        let events = em.drain();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::PartStart(p) if p.index == THINKING_PART_INDEX)),
            "a signature-only thought part must open the thinking lane"
        );
        let delta = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::IndexedDelta(d) => Some(d.clone()),
                _ => None,
            })
            .expect("expected a Thinking delta for the signature");
        match delta.delta {
            DeltaPart::Thinking {
                text, signature, ..
            } => {
                assert_eq!(text, "");
                assert_eq!(signature.as_deref(), Some("c2lnbmF0dXJl"));
            }
            other => panic!("expected a Thinking delta, got {other:?}"),
        }
    }

    #[test]
    fn an_empty_unsigned_thought_part_yields_nothing() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{ "thought": true }]
                }
            }]
        }));
        let events = em.drain();
        assert!(
            events.is_empty(),
            "a thought part carrying neither text nor a signature must yield no events: {events:?}"
        );
    }

    #[test]
    fn build_response_captures_thought_parts_with_their_signatures() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        { "text": "pondering", "thought": true, "thoughtSignature": "c2ln" },
                        { "text": "the answer" },
                        { "thought": true, "thoughtSignature": "c2lnMg==" }
                    ]
                },
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        let parts = &response.message.parts;
        assert_eq!(parts.len(), 3, "two thought parts and one text part");
        match &parts[0] {
            MessagePart::Thinking {
                text,
                signature,
                redacted,
            } => {
                assert_eq!(text, "pondering");
                assert_eq!(signature.as_deref(), Some("c2ln"));
                assert!(redacted.is_none());
            }
            other => panic!("expected a Thinking part, got {other:?}"),
        }
        assert!(matches!(&parts[1], MessagePart::Text { text } if text == "the answer"));
        match &parts[2] {
            MessagePart::Thinking {
                text, signature, ..
            } => {
                assert_eq!(text, "");
                assert_eq!(signature.as_deref(), Some("c2lnMg=="));
            }
            other => panic!("expected a Thinking part, got {other:?}"),
        }
    }

    #[test]
    fn build_response_skips_an_empty_unsigned_thought_part() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        { "thought": true },
                        { "text": "the answer" }
                    ]
                },
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.message.parts.len(), 1);
        assert!(
            matches!(&response.message.parts[0], MessagePart::Text { text } if text == "the answer")
        );
    }

    #[test]
    fn signed_thinking_parts_ride_gemini_requests_natively() {
        let msgs = vec![Message::new(
            Role::Assistant,
            vec![
                MessagePart::Thinking {
                    text: "step 1".into(),
                    signature: Some("c2lnbmF0dXJl".into()),
                    redacted: None,
                },
                MessagePart::ToolCall {
                    id: "call_1".into(),
                    name: "echo".into(),
                    input: serde_json::json!({"msg": "hi"}),
                    signature: None,
                },
            ],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(
            parts.len(),
            2,
            "the signed part and the tool call: {parts:?}"
        );
        assert_eq!(parts[0]["text"], "step 1");
        assert_eq!(parts[0]["thought"], true);
        assert_eq!(parts[0]["thoughtSignature"], "c2lnbmF0dXJl");
    }

    #[test]
    fn unsigned_thinking_parts_stay_skipped_on_the_gemini_wire() {
        let msgs = vec![Message::new(
            Role::Assistant,
            vec![
                MessagePart::Thinking {
                    text: "step 1".into(),
                    signature: None,
                    redacted: None,
                },
                MessagePart::text("the answer"),
            ],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 1, "unsigned thinking must not ride: {parts:?}");
        assert_eq!(parts[0]["text"], "the answer");
        assert!(
            parts[0].get("thoughtSignature").is_none(),
            "no signature may be synthesized for an unsigned part"
        );
    }

    #[test]
    fn a_function_call_part_signature_latches_onto_the_call() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": {"name": "echo", "args": {}},
                        "thoughtSignature": "sig-fc"
                    }]
                }
            }]
        }));
        let events = em.drain();
        let mut acc = crate::stream::StreamAccumulator::new();
        for ev in &events {
            acc.process(ev).unwrap();
        }
        let built = acc.build();
        match built.parts.first().expect("the call builds a part") {
            MessagePart::ToolCall {
                name, signature, ..
            } => {
                assert_eq!(name, "echo");
                assert_eq!(
                    signature.as_deref(),
                    Some("sig-fc"),
                    "the signature riding the call part is the continuity token and must survive the turn"
                );
            }
            other => panic!("expected a ToolCall part, got {other:?}"),
        }
    }

    #[test]
    fn adjacent_thought_parts_across_chunks_stay_separate_signed_parts() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{"text": "alpha", "thought": true, "thoughtSignature": "sig-1"}]
                }
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{"text": "beta", "thought": true, "thoughtSignature": "sig-2"}]
                }
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        let mut acc = crate::stream::StreamAccumulator::new();
        for ev in &events {
            acc.process(ev).unwrap();
        }
        let built = acc.build();
        let shapes: Vec<(String, Option<String>)> = built
            .parts
            .iter()
            .filter_map(|p| match p {
                MessagePart::Thinking {
                    text, signature, ..
                } => Some((text.clone(), signature.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            shapes,
            vec![
                ("alpha".to_string(), Some("sig-1".to_string())),
                ("beta".to_string(), Some("sig-2".to_string())),
            ],
            "each thought part keeps its own signature — a merged lane destroys the earlier token: {events:?}"
        );
    }

    #[test]
    fn cross_chunk_unsigned_fragments_accumulate_into_one_signed_part() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{"text": "alpha ", "thought": true}]
                }
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{"text": "beta", "thought": true, "thoughtSignature": "sig-final"}]
                }
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        let mut acc = crate::stream::StreamAccumulator::new();
        for ev in &events {
            acc.process(ev).unwrap();
        }
        let built = acc.build();
        let shapes: Vec<(String, Option<String>)> = built
            .parts
            .iter()
            .filter_map(|p| match p {
                MessagePart::Thinking {
                    text, signature, ..
                } => Some((text.clone(), signature.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            shapes,
            vec![("alpha beta".to_string(), Some("sig-final".to_string()))],
            "a thought streamed as fragments across chunks rebuilds as one complete part \
             carrying the signature computed over the whole summary — a split on the chunk \
             boundary would replay a truncated fragment under that signature: {events:?}"
        );
    }

    proptest::proptest! {
        /// Every signature delivered on a generated wire — on a thought
        /// delta, a signature-only part, or a function call — appears
        /// exactly once among the built parts, whatever the fragmenting
        /// and interleaving around it: no loss, no duplication, order of
        /// first delivery preserved.
        #[test]
        fn generated_gemini_wires_conserve_every_signature(
            plan in proptest::collection::vec(
                proptest::collection::vec(0..6usize, 0..=4),
                1..=6
            ),
        ) {
            let kinds = [
                "unsigned-thought",
                "signed-thought",
                "sig-only",
                "text",
                "call",
                "signed-call",
            ];
            let mut delivered: Vec<(usize, String)> = Vec::new();
            let mut chunks: Vec<serde_json::Value> = Vec::new();
            let mut counter = 0usize;
            for step in &plan {
                let mut parts = Vec::new();
                for kind_index in step {
                    counter = counter.saturating_add(1);
                    let sig = format!("sig-{counter}");
                    let kind = kinds
                        .get(kind_index.checked_rem(kinds.len()).unwrap_or(0))
                        .copied()
                        .unwrap_or("unsigned-thought");
                    match kind {
                        "unsigned-thought" => parts.push(serde_json::json!({"text": format!("t{counter}"), "thought": true})),
                        "signed-thought" => {
                            parts.push(serde_json::json!({"text": format!("t{counter}"), "thought": true, "thoughtSignature": sig}));
                            delivered.push((counter, sig));
                        }
                        "sig-only" => {
                            parts.push(serde_json::json!({"thoughtSignature": sig}));
                            delivered.push((counter, sig));
                        }
                        "text" => parts.push(serde_json::json!({"text": format!("t{counter}")})),
                        "call" => parts.push(serde_json::json!({"functionCall": {"name": format!("c{counter}"), "args": {}}})),
                        _ => {
                            parts.push(serde_json::json!({"functionCall": {"name": format!("c{counter}"), "args": {}}, "thoughtSignature": sig}));
                            delivered.push((counter, sig));
                        }
                    }
                }
                chunks.push(serde_json::json!({"candidates": [{"content": {"parts": parts}}]}));
            }
            chunks.push(serde_json::json!({"candidates": [{"finishReason": "STOP"}]}));

            let mut em = StreamEmitter::default();
            em.started = true;
            let mut events: Vec<StreamEvent> = Vec::new();
            for chunk in &chunks {
                em.process_chunk(chunk);
                events.extend(em.drain());
            }
            let mut acc = crate::stream::StreamAccumulator::new();
            for ev in &events {
                acc.process(ev).unwrap();
            }
            let built: Vec<(usize, String)> = acc
                .build()
                .parts
                .iter()
                .filter_map(|p| match p {
                    MessagePart::Thinking { signature, .. } | MessagePart::ToolCall { signature, .. } => {
                        signature.as_ref().and_then(|sig| {
                            sig.strip_prefix("sig-")
                                .and_then(|n| n.parse::<usize>().ok())
                                .map(|n| (n, sig.clone()))
                        })
                    }
                    _ => None,
                })
                .collect();
            let mut expected = delivered;
            expected.sort_by_key(|(n, _)| *n);
            let mut actual = built;
            actual.sort_by_key(|(n, _)| *n);
            proptest::prop_assert_eq!(
                actual,
                expected,
                "every delivered signature survives exactly once, in delivery order"
            );
        }
    }

    #[test]
    fn a_signature_only_part_does_not_merge_with_a_following_thought_part() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"thoughtSignature": "sig-a"},
                        {"text": "t", "thought": true, "thoughtSignature": "sig-b"}
                    ]
                }
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        let mut acc = crate::stream::StreamAccumulator::new();
        for ev in &events {
            acc.process(ev).unwrap();
        }
        let shapes: Vec<(String, Option<String>)> = acc
            .build()
            .parts
            .iter()
            .filter_map(|p| match p {
                MessagePart::Thinking {
                    text, signature, ..
                } => Some((text.clone(), signature.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            shapes,
            vec![
                (String::new(), Some("sig-a".to_string())),
                ("t".to_string(), Some("sig-b".to_string())),
            ],
            "the signature-only part closes at its delta, so the following \
             thought opens a fresh slot — a merge would let the second \
             signature overwrite the first with no signal: {events:?}"
        );
    }

    #[test]
    fn a_signature_only_part_splits_the_text_around_it() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "a"},
                        {"thoughtSignature": "s"},
                        {"text": "b"}
                    ]
                }
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        let mut acc = crate::stream::StreamAccumulator::new();
        for ev in &events {
            acc.process(ev).unwrap();
        }
        let built = acc.build();
        let rendered: Vec<String> = built
            .parts
            .iter()
            .filter_map(|p| match p {
                MessagePart::Text { text } => Some(format!("text:{text}")),
                MessagePart::Thinking {
                    text, signature, ..
                } => Some(format!(
                    "thought:{text}?{}",
                    signature.as_deref().unwrap_or_default()
                )),
                _ => None,
            })
            .collect();
        assert_eq!(
            rendered,
            vec![
                "text:a".to_string(),
                "thought:?s".to_string(),
                "text:b".to_string(),
            ],
            "the boundary closes the open text lane, so text around it stays \
             in its own parts — the assembled response keeps all three: {events:?}"
        );
    }

    #[test]
    fn both_transports_capture_a_thought_call_signature_once_on_the_call() {
        let parts = serde_json::json!([{
            "text": "hm",
            "thought": true,
            "thoughtSignature": "sig-fc",
            "functionCall": {"name": "echo", "args": {}}
        }]);
        let streamed = {
            let mut em = StreamEmitter::default();
            em.started = true;
            em.process_chunk(&serde_json::json!({
                "candidates": [{"content": {"parts": parts}}]
            }));
            em.process_chunk(&serde_json::json!({
                "candidates": [{"finishReason": "STOP"}]
            }));
            let events = em.drain();
            let mut acc = crate::stream::StreamAccumulator::new();
            for ev in &events {
                acc.process(ev).unwrap();
            }
            acc.build()
        };
        let plain = GeminiClient::build_response(&serde_json::json!({
            "candidates": [{
                "content": {"parts": parts},
                "finishReason": "STOP"
            }]
        }));
        // The signature agreement is what this shape owns: both transports
        // capture it exactly once, on the call. (The mixed part's *text*
        // diverges — the streaming arm dispatches a call-carrying part
        // before its text lane, a drop outside this pin's scope.)
        let signatures = |msg: &crate::message::Message| -> Vec<(&'static str, String)> {
            msg.parts
                .iter()
                .filter_map(|p| match p {
                    MessagePart::Thinking { signature, .. } => signature
                        .as_deref()
                        .map(|sig| ("thinking", sig.to_string())),
                    MessagePart::ToolCall { signature, .. } => {
                        signature.as_deref().map(|sig| ("call", sig.to_string()))
                    }
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            signatures(&streamed),
            vec![("call", "sig-fc".to_string())],
            "streaming captures the signature once, on the call"
        );
        assert_eq!(
            signatures(&plain.message),
            vec![("call", "sig-fc".to_string())],
            "non-streaming captures the signature once, on the call — the \
             never-twice rule holds on both transports for this shape"
        );
    }

    #[test]
    fn two_signed_thought_parts_in_one_chunk_stay_separate_parts() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "alpha", "thought": true, "thoughtSignature": "sig-1"},
                        {"text": "beta", "thought": true, "thoughtSignature": "sig-2"}
                    ]
                }
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        let mut acc = crate::stream::StreamAccumulator::new();
        for ev in &events {
            acc.process(ev).unwrap();
        }
        let built = acc.build();
        let shapes: Vec<(String, Option<String>)> = built
            .parts
            .iter()
            .filter_map(|p| match p {
                MessagePart::Thinking {
                    text, signature, ..
                } => Some((text.clone(), signature.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            shapes,
            vec![
                ("alpha".to_string(), Some("sig-1".to_string())),
                ("beta".to_string(), Some("sig-2".to_string())),
            ],
            "two thought parts inside one chunk's parts array are two logical parts, \
             matching the assembled response the non-streaming reader sees: {events:?}"
        );
    }

    #[test]
    fn build_response_captures_a_bare_signature_part() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"thoughtSignature": "sig-bare"},
                        {"text": "the answer"}
                    ]
                },
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        let parts = &response.message.parts;
        assert_eq!(
            parts.len(),
            2,
            "the signature part then the text part: {parts:?}"
        );
        match &parts[0] {
            MessagePart::Thinking {
                text, signature, ..
            } => {
                assert_eq!(text, "");
                assert_eq!(
                    signature.as_deref(),
                    Some("sig-bare"),
                    "a signature part carrying neither text nor a call is captured, \
                     symmetric with the streaming arm"
                );
            }
            other => panic!("expected a Thinking part, got {other:?}"),
        }
        assert!(matches!(&parts[1], MessagePart::Text { text } if text == "the answer"));
    }

    #[test]
    fn a_signature_on_a_final_text_part_rides_as_a_signature_only_thinking_part() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{"text": "the answer", "thoughtSignature": "sig-final"}]
                }
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        let mut acc = crate::stream::StreamAccumulator::new();
        for ev in &events {
            acc.process(ev).unwrap();
        }
        let built = acc.build();
        assert_eq!(
            built.parts.len(),
            2,
            "the signature part then the text part"
        );
        match &built.parts[0] {
            MessagePart::Thinking {
                text, signature, ..
            } => {
                assert_eq!(text, "");
                assert_eq!(signature.as_deref(), Some("sig-final"));
            }
            other => panic!("expected a Thinking part, got {other:?}"),
        }
        assert!(matches!(&built.parts[1], MessagePart::Text { text } if text == "the answer"));
    }

    #[test]
    fn build_response_captures_a_signature_on_the_function_call_part() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"functionCall": {"name": "echo", "args": {}}, "thoughtSignature": "sig-fc"}
                    ]
                },
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        match response
            .message
            .parts
            .first()
            .expect("the call builds a part")
        {
            MessagePart::ToolCall {
                name, signature, ..
            } => {
                assert_eq!(name, "echo");
                assert_eq!(signature.as_deref(), Some("sig-fc"));
            }
            other => panic!("expected a ToolCall part, got {other:?}"),
        }
    }

    #[test]
    fn build_response_carries_a_final_part_signature_as_a_thinking_part() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{"text": "the answer", "thoughtSignature": "sig-final"}]
                },
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        let parts = &response.message.parts;
        assert_eq!(
            parts.len(),
            2,
            "the signature part then the text part: {parts:?}"
        );
        match &parts[0] {
            MessagePart::Thinking {
                text, signature, ..
            } => {
                assert_eq!(text, "");
                assert_eq!(signature.as_deref(), Some("sig-final"));
            }
            other => panic!("expected a Thinking part, got {other:?}"),
        }
        assert!(matches!(&parts[1], MessagePart::Text { text } if text == "the answer"));
    }

    #[test]
    fn a_signature_on_a_part_holding_text_and_a_call_rides_the_call_once() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "calling now",
                        "functionCall": {"name": "echo", "args": {}},
                        "thoughtSignature": "sig-fc"
                    }]
                },
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        let parts = &response.message.parts;
        assert_eq!(
            parts.len(),
            2,
            "the text and the call, with no duplicate signature part: {parts:?}"
        );
        assert!(matches!(&parts[0], MessagePart::Text { text } if text == "calling now"));
        match &parts[1] {
            MessagePart::ToolCall { signature, .. } => {
                assert_eq!(signature.as_deref(), Some("sig-fc"));
            }
            other => panic!("expected a ToolCall part, got {other:?}"),
        }
    }

    #[test]
    fn a_signature_on_a_thought_part_with_a_call_rides_the_call_once() {
        // Out-of-contract wire (Google documents no `thought: true` on a
        // function-call part), but the capture rule is total: the call is
        // the signature's carrier when one rides the part, so the thinking
        // half stays unsigned rather than duplicating the token.
        let raw = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "hm",
                        "thought": true,
                        "thoughtSignature": "sig-fc",
                        "functionCall": {"name": "echo", "args": {}}
                    }]
                },
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        let parts = &response.message.parts;
        assert_eq!(parts.len(), 2, "the thinking text and the call: {parts:?}");
        match &parts[0] {
            MessagePart::Thinking {
                text, signature, ..
            } => {
                assert_eq!(text, "hm");
                assert!(
                    signature.is_none(),
                    "the signature rides the call alone, never twice"
                );
            }
            other => panic!("expected a Thinking part, got {other:?}"),
        }
        match &parts[1] {
            MessagePart::ToolCall { signature, .. } => {
                assert_eq!(signature.as_deref(), Some("sig-fc"));
            }
            other => panic!("expected a ToolCall part, got {other:?}"),
        }
    }

    #[test]
    fn an_empty_text_signed_thinking_part_rides_with_its_empty_text() {
        let msgs = vec![Message::new(
            Role::Assistant,
            vec![MessagePart::Thinking {
                text: String::new(),
                signature: Some("sig-1".into()),
                redacted: None,
            }],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 1, "the signature-only part rides: {parts:?}");
        assert_eq!(parts[0]["text"], "", "the empty text rides verbatim");
        assert_eq!(parts[0]["thought"], true);
        assert_eq!(parts[0]["thoughtSignature"], "sig-1");
    }

    #[test]
    fn two_signed_calls_in_one_response_each_keep_their_own_signature() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"functionCall": {"name": "first", "args": {}}, "thoughtSignature": "sig-1"},
                        {"functionCall": {"name": "second", "args": {}}, "thoughtSignature": "sig-2"}
                    ]
                }
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        let mut acc = crate::stream::StreamAccumulator::new();
        for ev in &events {
            acc.process(ev).unwrap();
        }
        let shapes: Vec<(String, Option<String>)> = acc
            .build()
            .parts
            .iter()
            .filter_map(|p| match p {
                MessagePart::ToolCall {
                    name, signature, ..
                } => Some((name.clone(), signature.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            shapes,
            vec![
                ("first".to_string(), Some("sig-1".to_string())),
                ("second".to_string(), Some("sig-2".to_string())),
            ],
            "each signed call keeps its own token — the per-index latch must not \
             share one signature across slots: {events:?}"
        );
    }

    #[test]
    fn a_both_payload_part_answers_with_its_signature_on_gemini() {
        let msgs = vec![Message::new(
            Role::Assistant,
            vec![MessagePart::Thinking {
                text: "pondering".into(),
                signature: Some("sig-1".into()),
                redacted: Some("b3BhcXVl".into()),
            }],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 1, "one thought part rides: {parts:?}");
        assert_eq!(parts[0]["thoughtSignature"], "sig-1");
        assert_eq!(parts[0]["thought"], true);
        assert!(
            parts
                .iter()
                .all(|p| p.get("redacted").is_none() && p.get("redactedContent").is_none()),
            "no redacted shape exists on this wire — the drop is the pinned rule, \
             not a silent accident"
        );
    }

    #[test]
    fn a_signed_call_rides_its_signature_beside_the_function_call() {
        let msgs = vec![Message::new(
            Role::Assistant,
            vec![MessagePart::tool_call_with_signature(
                "call_1",
                "echo",
                serde_json::json!({"msg": "hi"}),
                Some("sig-fc".into()),
            )],
        )];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 1, "one call part: {parts:?}");
        assert_eq!(parts[0]["functionCall"]["name"], "echo");
        assert_eq!(
            parts[0]["thoughtSignature"], "sig-fc",
            "the signature rides beside the call, the shape it arrived in"
        );
    }

    #[test]
    fn emitter_text_part_does_not_open_thinking_lane() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "visible answer"
                    }]
                }
            }]
        }));
        let events = em.drain();
        assert!(
            !events.iter().any(|e| matches!(
                e,
                StreamEvent::IndexedDelta(IndexedDelta {
                    delta: DeltaPart::Thinking { .. },
                    ..
                })
            )),
            "thought field absent must not produce a Thinking delta"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                StreamEvent::IndexedDelta(IndexedDelta {
                    delta: DeltaPart::Text { .. },
                    ..
                })
            )),
            "plain text part must produce a Text delta"
        );
    }

    #[test]
    fn emitter_thought_and_text_parts_interleave() {
        // Gemini interleaves thought and text parts in the same parts[] array.
        // When the lane changes the emitter closes the previous lane with an
        // addressed PartStop before opening the next, keeping at most one
        // content lane open at any time.
        let mut em = StreamEmitter::default();
        em.started = true;

        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "step 1", "thought": true},
                        {"text": "answer", "thought": false}
                    ]
                }
            }]
        }));
        let events = em.drain();
        let deltas: Vec<&IndexedDelta> = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::IndexedDelta(d) => Some(d),
                _ => None,
            })
            .collect();
        assert_eq!(deltas.len(), 2);
        assert!(
            matches!(deltas[0].delta, DeltaPart::Thinking { ref text, .. } if text == "step 1"),
            "first delta must be the thinking fragment, got {:?}",
            deltas[0].delta
        );
        assert_eq!(deltas[0].index, THINKING_PART_INDEX);
        assert!(
            matches!(deltas[1].delta, DeltaPart::Text { ref text } if text == "answer"),
            "second delta must be the text fragment, got {:?}",
            deltas[1].delta
        );
        assert_eq!(deltas[1].index, TEXT_PART_INDEX);
        // The lane switch between the two deltas must emit exactly one
        // PartStop for the thinking lane before the text PartStart.
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, StreamEvent::PartStop { .. }))
                .count(),
            1,
            "lane switch must close the thinking lane"
        );
    }

    #[test]
    fn emitter_text_to_thought_lane_switch_emits_part_stop() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "visible", "thought": false}]}
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "thinking…", "thought": true}]}
            }]
        }));
        let events = em.drain();
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, StreamEvent::PartStop { .. }))
                .count(),
            1,
            "lane switch must close the text lane"
        );
    }

    #[test]
    fn emitter_finish_closes_thinking_lane() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{"text": "thinking…", "thought": true}]
                }
            }]
        }));
        em.drain();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        // The thinking lane was open; finish must close it with a PartStop.
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::PartStop { .. })),
            "finish must emit PartStop for the open thinking lane"
        );
    }

    #[test]
    fn request_body_includes_thinking_config_when_opted_in() {
        // Opt-in: includeThoughts injected only when the caller asked for it.
        let msgs = vec![Message::user("hi")];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, true, None);

        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["includeThoughts"], true,
            "includeThoughts must be injected when include_thoughts=true"
        );
    }

    #[test]
    fn request_body_omits_thinking_config_by_default() {
        // Default: includeThoughts NOT injected (non-reasoning models reject
        // it with 400 INVALID_ARGUMENT). generationConfig should be absent
        // entirely when there's nothing else to put in it either.
        let msgs = vec![Message::user("hi")];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);

        assert!(
            body.get("generationConfig").is_none(),
            "generationConfig must be omitted when include_thoughts=false and no response_format"
        );
    }

    #[test]
    fn request_body_thinking_config_composes_with_response_format() {
        // Both thinkingConfig and responseJsonSchema land under generationConfig.
        let msgs = vec![Message::user("hi")];
        let rf = crate::structured::ResponseFormat::new(
            "result",
            serde_json::json!({"type": "object", "properties": {"x": {"type": "string"}}}),
        );
        let body = build_request_body(
            &msgs,
            None,
            None,
            Some(&rf),
            &ToolConstraint::None,
            true,
            None,
        );

        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["includeThoughts"],
            true
        );
        assert_eq!(
            body["generationConfig"]["responseMimeType"],
            "application/json"
        );
        assert_eq!(
            body["generationConfig"]["responseJsonSchema"],
            serde_json::json!({"type": "object", "properties": {"x": {"type": "string"}}})
        );
    }

    #[test]
    fn emitter_finish_reason_end_turn() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "hi"}]}}]
        }));
        em.drain();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::PartStop { .. }))
        );
        assert!(
            matches!(em.text, PartLane::Closed),
            "extract_finish_reason must close the text lane in state, not just emit PartStop"
        );
        let md = events
            .iter()
            .find(|e| matches!(e, StreamEvent::MessageDelta(_)));
        if let Some(StreamEvent::MessageDelta(d)) = md {
            assert_eq!(d.delta.stop_reason.as_deref(), Some("end_turn"));
        } else {
            panic!("expected MessageDelta");
        }
    }

    #[test]
    fn emitter_finish_reason_max_tokens() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "hi"}]}}]
        }));
        em.drain();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "MAX_TOKENS"}]
        }));
        let events = em.drain();
        let md = events
            .iter()
            .find(|e| matches!(e, StreamEvent::MessageDelta(_)));
        if let Some(StreamEvent::MessageDelta(d)) = md {
            assert_eq!(d.delta.stop_reason.as_deref(), Some("max_tokens"));
        } else {
            panic!("expected MessageDelta");
        }
    }

    #[test]
    fn emitter_duplicate_finish_reason_is_noop() {
        // A second finishReason chunk (e.g. from a proxy/gateway that re-emits)
        // must not produce duplicate PartStop / MessageDelta events.
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "hi"}]}}]
        }));
        em.drain();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let first = em.drain();
        let first_deltas = first
            .iter()
            .filter(|e| matches!(e, StreamEvent::MessageDelta(_)))
            .count();
        let first_stops = first
            .iter()
            .filter(|e| matches!(e, StreamEvent::PartStop { .. }))
            .count();

        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let second = em.drain();

        assert_eq!(first_deltas, 1, "first finishReason emits one MessageDelta");
        assert_eq!(first_stops, 1, "first finishReason emits one PartStop");
        assert!(
            second.is_empty(),
            "second finishReason must produce no events, got {second:?}"
        );
    }

    #[test]
    fn emitter_function_call_after_text_closes_text_lane() {
        // When a functionCall arrives after the text lane has been streaming,
        // the emitter must close the text lane with a PartStop before opening
        // the tool part. Both reuse TEXT_PART_INDEX; without the close the
        // accumulator would clobber the text buffer with tool state.
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "calling tool", "thought": false}]}
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{"functionCall": {"name": "search", "args": {"q": "rust"}}}]
                }
            }]
        }));
        let events = em.drain();

        // Exactly one PartStop for the text lane (between the text delta and
        // the tool PartStart).
        let stops = events
            .iter()
            .filter(|e| matches!(e, StreamEvent::PartStop { .. }))
            .count();
        assert_eq!(stops, 2, "text lane closed + tool part closed");

        // Ordering: TextDelta → PartStop → tool PartStart.
        let text_delta_idx = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    StreamEvent::IndexedDelta(IndexedDelta {
                        delta: DeltaPart::Text { .. },
                        ..
                    })
                )
            })
            .expect("Text delta present");
        let stop_idx = events
            .iter()
            .position(|e| matches!(e, StreamEvent::PartStop { .. }))
            .expect("PartStop present");
        let tool_start_idx = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    StreamEvent::PartStart(PartStart {
                        part: Some(MessagePart::ToolCall { .. }),
                        ..
                    })
                )
            })
            .expect("Tool PartStart present");
        assert!(text_delta_idx < stop_idx, "text delta before PartStop");
        assert!(stop_idx < tool_start_idx, "PartStop before tool PartStart");
    }

    #[test]
    fn emitter_function_call_at_nonzero_part_index() {
        // A functionCall may appear at parts[1] (or later) when Gemini
        // interleaves a thought part with a tool call in the same chunk.
        // The emitter must scan all parts, not just parts[0].
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "reasoning about the call", "thought": true},
                        {"functionCall": {"name": "search", "args": {"q": "rust"}}}
                    ]
                }
            }]
        }));
        let events = em.drain();
        assert!(
            events.iter().any(|e| matches!(
                e,
                StreamEvent::PartStart(PartStart {
                    part: Some(MessagePart::ToolCall { name, .. }),
                    ..
                }) if name == "search"
            )),
            "functionCall at parts[1] must be found and emitted"
        );
    }

    #[test]
    fn emitter_no_function_call_does_nothing() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "just text"},
                        {"text": "more text"}
                    ]
                }
            }]
        }));
        let events = em.drain();
        assert!(
            !events.iter().any(|e| matches!(
                e,
                StreamEvent::PartStart(PartStart {
                    part: Some(MessagePart::ToolCall { .. }),
                    ..
                })
            )),
            "no functionCall in any part must not emit a tool PartStart"
        );
    }

    #[test]
    fn emitter_finish_emits_no_stop_without_a_finish_reason() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.terminal = TerminalStage::Pending;

        let events = em.finish().expect("no recorded error");
        assert!(
            events
                .iter()
                .all(|e| !matches!(e, StreamEvent::MessageStop)),
            "a stream that ends without finishReason is truncated — no synthetic stop may dress it up"
        );
    }

    #[test]
    fn emitter_finish_noop_if_already_stopped() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.terminal = TerminalStage::Terminal;

        let events = em.finish().expect("no recorded error");
        assert!(events.is_empty());
    }

    #[test]
    fn gemini_error_chunk_terminates_with_error() {
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "partial"}]}}]
        }));
        em.process_chunk(&serde_json::json!({
            "error": {"code": 503, "message": "The model is overloaded", "status": "UNAVAILABLE"}
        }));
        assert!(
            em.error_recorded(),
            "a top-level error chunk must be recorded"
        );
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
            err.to_string().contains("UNAVAILABLE"),
            "the terminal error must name the provider's status: {err}"
        );
        assert!(
            err.to_string().contains("The model is overloaded"),
            "the terminal error must carry the provider's message: {err}"
        );
        assert!(
            matches!(err, ApiError::RateLimit { .. }),
            "a 503/UNAVAILABLE chunk is the SSE form of an overloaded status \
             and must classify as RateLimit"
        );
    }

    #[test]
    fn an_error_chunk_abandons_the_open_thought_lane_and_errors_at_finish() {
        // Poison mid-transition on the fidelity lane: a signed thought
        // part closed by its own terminator is history the accumulator
        // holds, but the unsigned fragment after it leaves the lane
        // open — no PartStop ever closes it, nothing builds from it,
        // and finish answers the error rather than letting the partial
        // turn masquerade as a complete one.
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {"parts": [
                    {"text": "alpha", "thought": true, "thoughtSignature": "sig-1"},
                    {"text": "beta ", "thought": true}
                ]}
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "error": {"code": 500, "message": "internal error", "status": "INTERNAL"}
        }));
        assert!(
            em.error_recorded(),
            "the error chunk must be recorded over the open lane"
        );
        let events = em.drain();
        let thinking_stops = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    StreamEvent::PartStop {
                        index: Some(THINKING_PART_INDEX)
                    }
                )
            })
            .count();
        assert_eq!(
            thinking_stops, 1,
            "only the signature terminator's PartStop exists — the lane the error \
             landed on is never closed: {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, StreamEvent::MessageStop)),
            "no clean MessageStop may ride alongside the failure: {events:?}"
        );
        let mut acc = crate::stream::StreamAccumulator::new();
        for ev in &events {
            acc.process(ev).unwrap();
        }
        let built = acc.build();
        match built.parts.as_slice() {
            [
                MessagePart::Thinking {
                    text, signature, ..
                },
            ] => {
                assert_eq!(text, "alpha");
                assert_eq!(
                    signature.as_deref(),
                    Some("sig-1"),
                    "the closed, signed part survives as history the handler can salvage"
                );
            }
            other => panic!(
                "exactly the closed signed part builds — the abandoned fragment \
                 yields nothing: {other:?}"
            ),
        }
        let err = em
            .finish()
            .expect_err("finish must surface the recorded error");
        assert!(
            err.to_string().contains("INTERNAL"),
            "the terminal error must name the provider's status: {err}"
        );
    }

    #[cfg(feature = "grammar")]
    #[tokio::test]
    async fn grammar_constraint_errors_loudly() {
        let client = GeminiClient::builder()
            .with_api_key("test")
            .build()
            .unwrap();
        let opts = crate::structured::RequestOptions::default().with_tool_constraint(
            crate::structured::ToolConstraint::Grammar(std::sync::Arc::new(
                crate::provider::grammar::JsonSchemaGrammar::from_schemas(&[])
                    .expect("an empty slice compiles"),
            )),
        );
        let mut stream =
            client.stream_messages_with_options(&crate::api::StreamRequest::new(vec![]), opts);
        let first = futures::StreamExt::next(&mut stream).await;
        assert!(
            matches!(&first, Some(Err(err)) if err.to_string().contains("grammar")),
            "a grammar constraint must be rejected, not silently downgraded: {first:?}"
        );
    }

    #[test]
    fn usage_from_an_earlier_chunk_survives_a_usageless_finish_chunk() {
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "partial"}]}}],
            "usageMetadata": {
                "promptTokenCount": 25,
                "candidatesTokenCount": 7,
                "thoughtsTokenCount": 3
            }
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        let usage = events.iter().find_map(|e| match e {
            StreamEvent::MessageDelta(MessageDelta { usage, .. }) => *usage,
            _ => None,
        });
        let usage = usage.expect("the terminal delta must carry usage");
        assert_eq!(usage.input_tokens, 25);
        assert_eq!(
            usage.output_tokens, 10,
            "candidatesTokenCount + thoughtsTokenCount, latched from the earlier chunk"
        );
    }

    #[test]
    fn extract_usage_reports_cached_and_reasoning_detail() {
        let raw = serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 1000,
                "candidatesTokenCount": 200,
                "thoughtsTokenCount": 300,
                "cachedContentTokenCount": 700
            }
        });
        let response = GeminiClient::build_response(&raw);
        let usage = response.usage.expect("usage");
        assert_eq!(usage.input_tokens, 1000);
        assert_eq!(
            usage.cached_input_tokens, 700,
            "cachedContentTokenCount is a subset of promptTokenCount — reported as-is"
        );
        assert_eq!(usage.reasoning_tokens, 300);
        assert_eq!(
            usage.output_tokens, 500,
            "candidates 200 + thoughts 300 — reasoning inside the output count"
        );
    }

    #[test]
    fn streaming_latch_carries_cached_and_reasoning_detail() {
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "partial"}]}}],
            "usageMetadata": {
                "promptTokenCount": 1000,
                "candidatesTokenCount": 200,
                "thoughtsTokenCount": 300,
                "cachedContentTokenCount": 700
            }
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        let usage = events.iter().find_map(|e| match e {
            StreamEvent::MessageDelta(MessageDelta { usage, .. }) => *usage,
            _ => None,
        });
        let usage = usage.expect("the terminal delta must carry usage");
        assert_eq!(usage.cached_input_tokens, 700);
        assert_eq!(usage.reasoning_tokens, 300);
        assert_eq!(usage.output_tokens, 500);
    }

    #[test]
    fn reasoning_is_inside_output_not_added() {
        let raw = serde_json::json!({
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 200,
                "thoughtsTokenCount": 300
            }
        });
        let usage = extract_usage(&raw).expect("usage");
        assert_eq!(
            usage.output_tokens, 500,
            "the fold is the invariant: output = candidates + thoughts, unchanged by the \
             reasoning field's arrival"
        );
        assert_eq!(usage.reasoning_tokens, 300);
        assert_eq!(
            usage.output_tokens.saturating_sub(usage.reasoning_tokens),
            200,
            "the visible-answer share is the output minus its reasoning share"
        );
    }

    #[test]
    fn a_final_gemini_report_omitting_detail_keeps_the_latched_share() {
        // The detail keys are optional on the wire: a cumulative final
        // report carrying only the prompt count must not zero the
        // shares an earlier report established.
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "partial"}]}}],
            "usageMetadata": {
                "promptTokenCount": 1000,
                "candidatesTokenCount": 200,
                "thoughtsTokenCount": 300,
                "cachedContentTokenCount": 700
            }
        }));
        em.process_chunk(&serde_json::json!({
            "usageMetadata": {
                "promptTokenCount": 1000,
                "candidatesTokenCount": 200
            }
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();
        let usage = events.iter().find_map(|e| match e {
            StreamEvent::MessageDelta(MessageDelta { usage, .. }) => *usage,
            _ => None,
        });
        let usage = usage.expect("the terminal delta must carry usage");
        assert_eq!(
            usage.cached_input_tokens, 700,
            "a final report without cachedContentTokenCount keeps the latched share"
        );
        assert_eq!(
            usage.reasoning_tokens, 300,
            "a final report without thoughtsTokenCount keeps the latched share"
        );
        assert_eq!(usage.input_tokens, 1000);
        assert_eq!(usage.output_tokens, 500);
    }

    #[test]
    fn oversized_gemini_counts_saturate_identically_on_both_paths() {
        let oversized = serde_json::json!({
            "usageMetadata": {
                "promptTokenCount": 4_294_967_296_u64,
                "candidatesTokenCount": 0,
                "thoughtsTokenCount": 5_000_000_000_u64,
                "cachedContentTokenCount": 4_294_967_296_u64
            }
        });
        let non_streamed = extract_usage(&oversized).expect("usage");

        let mut em = StreamEmitter::default();
        em.process_chunk(&oversized);
        em.process_chunk(&serde_json::json!({"candidates": [{"finishReason": "STOP"}]}));
        let events = em.drain();
        let streamed = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta(MessageDelta { usage, .. }) => *usage,
                _ => None,
            })
            .expect("the terminal delta must carry usage");

        assert_eq!(
            non_streamed, streamed,
            "one wire value, one result: the non-streaming path reads {non_streamed:?} \
             while the streaming latch reads {streamed:?}"
        );
        assert_eq!(non_streamed.input_tokens, u32::MAX);
        assert_eq!(non_streamed.reasoning_tokens, u32::MAX);
        assert_eq!(non_streamed.cached_input_tokens, u32::MAX);
    }

    #[test]
    fn a_generated_counts_sweep_holds_the_gemini_subset_invariants() {
        // Deterministic xorshift over the counts' corner space (TESTING
        // doctrine: fixed seed, same cases every run): a wire-valid
        // report — cached a subset of the prompt — must parse to a
        // Usage holding the subset relations, and both paths must
        // agree on every draw.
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
                _ => u64::from(u32::MAX) + next() % 100_000 + 1,
            };
            let cached = if prompt == 0 {
                0
            } else {
                next() % (prompt + 1)
            };
            let candidates = if prompt == 0 {
                next() % 999 + 1
            } else {
                next() % 1_000
            };
            let thoughts = match next() % 4 {
                3 => u64::from(u32::MAX) + next() % 100_000 + 1,
                _ => next() % 1_000,
            };
            oversize_cases += usize::from(prompt > u64::from(u32::MAX));
            let raw = serde_json::json!({
                "usageMetadata": {
                    "promptTokenCount": prompt,
                    "candidatesTokenCount": candidates,
                    "thoughtsTokenCount": thoughts,
                    "cachedContentTokenCount": cached
                }
            });
            let parsed = extract_usage(&raw).expect("a non-zero report parses");

            let mut em = StreamEmitter::default();
            em.process_chunk(&raw);
            em.process_chunk(&serde_json::json!({"candidates": [{"finishReason": "STOP"}]}));
            let events = em.drain();
            let streamed = events
                .iter()
                .find_map(|e| match e {
                    StreamEvent::MessageDelta(MessageDelta { usage, .. }) => *usage,
                    _ => None,
                })
                .expect("the terminal delta must carry usage");
            assert_eq!(
                parsed, streamed,
                "draw agrees on both paths: {parsed:?} vs {streamed:?}"
            );

            assert!(
                parsed.cached_input_tokens <= parsed.input_tokens,
                "cached {cached} of prompt {prompt} must stay a subset: {parsed:?}"
            );
            assert!(
                parsed.reasoning_tokens <= parsed.output_tokens,
                "thoughts {thoughts} of output {candidates}+{thoughts} must stay a \
                 subset: {parsed:?}"
            );
        }
        assert!(
            oversize_cases > 0,
            "anti-vacuity: the sweep really drew above-u32 counts"
        );
    }

    #[test]
    fn gemini_rate_limit_error_chunk_classifies_as_rate_limit() {
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "error": {"code": 429, "message": "Resource exhausted", "status": "RESOURCE_EXHAUSTED"}
        }));
        let err = em
            .finish()
            .expect_err("finish must surface the recorded error");
        assert!(
            matches!(err, ApiError::RateLimit { .. }),
            "a 429/RESOURCE_EXHAUSTED chunk must classify as RateLimit"
        );
    }

    #[test]
    fn gemini_non_rate_limit_error_chunk_stays_a_provider_error() {
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "error": {"code": 400, "message": "API key not valid", "status": "INVALID_ARGUMENT"}
        }));
        let err = em
            .finish()
            .expect_err("finish must surface the recorded error");
        assert!(
            !matches!(err, ApiError::RateLimit { .. }),
            "non-rate-limit errors stay provider errors: {err}"
        );
    }

    #[test]
    fn emitter_finish_reason_does_not_suppress_message_stop() {
        // Regression: extract_finish_reason advances the terminal stage,
        // but finish() must still emit MessageStop. Previously both used the
        // same `finished` flag, causing finish() to skip MessageStop after
        // a finishReason chunk.
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        em.drain();
        assert!(matches!(em.terminal, TerminalStage::FinishReasonSeen));
        let events = em.finish().expect("no recorded error");
        assert!(
            events.iter().any(|e| matches!(e, StreamEvent::MessageStop)),
            "MessageStop must be emitted even after finishReason was processed"
        );
    }

    #[test]
    fn emitter_finish_reason_after_finish_advances_to_terminal() {
        // A finishReason arriving after a truncated finish() (no stop was
        // emitted) still emits its own MessageDelta and completes the
        // stream; a *second* such chunk must be a no-op once Terminal is
        // reached.
        let mut em = StreamEmitter::default();
        em.started = true;
        let empty = em.finish().expect("no recorded error");
        assert!(
            empty.is_empty(),
            "a truncated finish emits nothing — the missing stop is the truncation signal"
        );
        assert!(matches!(em.terminal, TerminalStage::Pending));

        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        assert!(
            matches!(em.terminal, TerminalStage::FinishReasonSeen),
            "a late finishReason after a truncated finish is still processed"
        );
        let late_events = em.drain();
        assert!(
            late_events
                .iter()
                .any(|e| matches!(e, StreamEvent::MessageDelta(_))),
            "the late finishReason still emits its MessageDelta"
        );

        let stop_events = em.finish().expect("no recorded error");
        assert!(
            stop_events
                .iter()
                .any(|e| matches!(e, StreamEvent::MessageStop)),
            "finish after the late finishReason must emit MessageStop"
        );
        assert!(matches!(em.terminal, TerminalStage::Terminal));

        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let duplicate_events = em.drain();
        assert!(
            duplicate_events.is_empty(),
            "a second late finishReason must be a no-op once Terminal is reached"
        );
    }

    #[test]
    fn sse_reader_take_line_extracts_newline() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: "data: hello\n".into(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        assert_eq!(reader.take_line().unwrap().unwrap(), "data: hello");
        assert!(reader.buf.is_empty());
    }

    #[test]
    fn sse_reader_take_line_none_without_newline() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: "partial".into(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        assert!(reader.take_line().unwrap().is_none());
    }

    #[test]
    fn sse_reader_take_line_multiple() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: "line1\nline2\n".into(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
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
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        assert_eq!(reader.take_line().unwrap().unwrap(), "data: hi");
    }

    #[test]
    fn builder_timeouts_applied_on_build() {
        let client = GeminiClient::builder()
            .with_api_key("test-key")
            .with_timeout(Duration::from_mins(3))
            .with_connect_timeout(Duration::from_secs(15))
            .build();
        assert!(client.is_ok(), "build should succeed with valid timeouts");
    }

    #[test]
    fn builder_include_thoughts_defaults_false() {
        let client = GeminiClient::builder()
            .with_api_key("test-key")
            .build()
            .unwrap();
        assert!(
            !client.include_thoughts,
            "include_thoughts must default to false (non-reasoning models reject thinkingConfig)"
        );
    }

    #[test]
    fn builder_include_thoughts_true_propagates_to_client() {
        let client = GeminiClient::builder()
            .with_api_key("test-key")
            .with_include_thoughts(true)
            .build()
            .unwrap();
        assert!(
            client.include_thoughts,
            "include_thoughts(true) must propagate to the built client"
        );
    }

    #[tokio::test]
    async fn sse_reader_take_line_splits_on_newline() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: "data: {\"candidates\":[]}\n\n".to_string().into_bytes(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        assert_eq!(
            reader.take_line().unwrap(),
            Some("data: {\"candidates\":[]}".to_string())
        );
        assert_eq!(reader.take_line().unwrap(), Some(String::new()));
        assert_eq!(reader.take_line().unwrap(), None);
    }

    #[tokio::test]
    async fn sse_reader_next_data_extracts_payload() {
        let chunk = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]}}]}\n\n";
        let stream = futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>(chunk.to_string().into())]);
        let mut reader = SseReader {
            bytes: Box::pin(stream),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let result = reader.next_gemini_data(|_| {}).await.unwrap();
        assert!(result.is_some());
        let json = result.unwrap();
        assert!(json["candidates"].is_array());
    }

    #[tokio::test]
    async fn sse_reader_next_data_malformed_returns_none() {
        let chunk = "data: not valid json\n\ndata: {\"ok\":true}\n\n";
        let stream = futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>(chunk.to_string().into())]);
        let mut reader = SseReader {
            bytes: Box::pin(stream),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        // First call should skip malformed and return the valid one.
        let result = reader.next_gemini_data(|_| {}).await.unwrap();
        assert!(result.is_some());
        let json = result.unwrap();
        assert_eq!(json["ok"], true);
    }

    #[tokio::test]
    async fn sse_reader_buffer_overflow_returns_error() {
        let huge = "x".repeat(2 * 1024 * 1024);
        let stream = futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>(huge.into())]);
        let mut reader = super::SseReader {
            bytes: Box::pin(stream),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let result = reader.next_gemini_data(|_| {}).await;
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
    fn request_body_response_format_injects_generation_config() {
        let msgs = vec![Message::user("hi")];
        let rf = crate::structured::ResponseFormat::new(
            "result",
            serde_json::json!({"type": "object", "properties": {"x": {"type": "string"}}}),
        );
        let body = build_request_body(
            &msgs,
            None,
            None,
            Some(&rf),
            &ToolConstraint::None,
            false,
            None,
        );

        assert_eq!(
            body["generationConfig"]["responseMimeType"],
            "application/json"
        );
        assert_eq!(
            body["generationConfig"]["responseJsonSchema"],
            serde_json::json!({"type": "object", "properties": {"x": {"type": "string"}}})
        );
    }

    #[test]
    fn request_body_generation_config_omitted_when_nothing_applies() {
        // Without response_format AND include_thoughts=false, generationConfig
        // has nothing to carry, so it must be absent entirely.
        let msgs = vec![Message::user("hi")];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);

        assert!(
            body.get("generationConfig").is_none(),
            "generationConfig must be omitted when there's nothing to put in it"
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
        let body = build_request_body(
            &msgs,
            None,
            Some(&[caller_tool]),
            Some(&rf),
            &ToolConstraint::None,
            false,
            None,
        );

        assert!(
            body.get("tools").is_none(),
            "tools should be suppressed when response_format is set"
        );
        assert!(body.get("generationConfig").is_some());
    }

    #[test]
    fn extract_structured_from_text_part() {
        let client = GeminiClient::builder()
            .with_api_key("test")
            .build()
            .unwrap();
        let message = Message::assistant(r#"{"tool": "write", "args": {}}"#);
        let value = client.extract_structured(&message);
        assert_eq!(value["tool"], "write");
    }

    #[test]
    fn extract_structured_prose_falls_back_to_string() {
        let client = GeminiClient::builder()
            .with_api_key("test")
            .build()
            .unwrap();
        let message = Message::assistant("I cannot produce that.");
        let value = client.extract_structured(&message);
        assert_eq!(value, serde_json::json!("I cannot produce that."));
    }

    #[test]
    fn build_response_maps_text_part_and_stop() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "hello gemini"}]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.message.role, Role::Assistant);
        assert_eq!(response.message.text_content(), "hello gemini");
        assert_eq!(response.stop_reason, StreamStopReason::EndTurn);
    }

    #[test]
    fn build_response_maps_function_call_part() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": {"name": "search", "args": {"q": "rust"}}
                    }]
                },
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.message.parts.len(), 1);
        match &response.message.parts[0] {
            MessagePart::ToolCall {
                id, name, input, ..
            } => {
                assert_eq!(id, "");
                assert_eq!(name, "search");
                assert_eq!(input, &serde_json::json!({"q": "rust"}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn build_response_parses_function_call_id() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"functionCall": {"id": "fc_42", "name": "search", "args": {}}}]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        match &response.message.parts[0] {
            MessagePart::ToolCall { id, name, .. } => {
                assert_eq!(id, "fc_42");
                assert_eq!(name, "search");
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn build_response_function_call_without_id_defaults_to_empty() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"functionCall": {"name": "search", "args": {}}}]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        match &response.message.parts[0] {
            MessagePart::ToolCall { id, .. } => assert_eq!(id, ""),
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn build_response_handles_text_and_function_call_in_one_part() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "Let me search",
                        "functionCall": {"name": "search", "args": {}}
                    }]
                },
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(
            response.message.parts.len(),
            2,
            "text + functionCall in one part should yield two MessageParts"
        );
        assert!(response.message.parts[0].is_text());
        assert!(response.message.parts[1].is_tool_call());
    }

    #[test]
    fn build_response_maps_max_tokens_finish_reason() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "truncated"}]},
                "finishReason": "MAX_TOKENS"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.stop_reason, StreamStopReason::MaxTokens);
    }

    #[test]
    fn build_response_safety_finish_reason_maps_to_end_turn() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "blocked"}]},
                "finishReason": "SAFETY"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.stop_reason, StreamStopReason::EndTurn);
    }

    #[test]
    fn build_response_missing_finish_reason_defaults_to_end_turn() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "hi"}]}
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.stop_reason, StreamStopReason::EndTurn);
    }

    #[test]
    fn build_response_missing_candidates_yields_empty_message() {
        let raw = serde_json::json!({});
        let response = GeminiClient::build_response(&raw);
        assert!(response.message.parts.is_empty());
        assert_eq!(response.stop_reason, StreamStopReason::EndTurn);
    }

    #[test]
    fn build_response_extracts_usage() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "hi"}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 25,
                "candidatesTokenCount": 10,
                "thoughtsTokenCount": 5
            }
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.usage.expect("usage").input_tokens, 25);
        assert_eq!(response.usage.expect("usage").output_tokens, 15);
    }

    #[test]
    fn build_response_usage_without_thoughts() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "hi"}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 8,
                "candidatesTokenCount": 4
            }
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.usage.expect("usage").input_tokens, 8);
        assert_eq!(response.usage.expect("usage").output_tokens, 4);
    }

    #[test]
    fn build_response_missing_usage_is_none() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "hi"}]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert!(response.usage.is_none());
    }

    #[test]
    fn build_response_multiple_function_calls_across_parts() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [
                    {"functionCall": {"name": "first", "args": {}}},
                    {"functionCall": {"name": "second", "args": {"n": 2}}}
                ]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.message.parts.len(), 2);
        match &response.message.parts[0] {
            MessagePart::ToolCall { name, .. } => assert_eq!(name, "first"),
            other => panic!("expected ToolCall, got {other:?}"),
        }
        match &response.message.parts[1] {
            MessagePart::ToolCall { name, .. } => assert_eq!(name, "second"),
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn build_response_function_call_missing_args_defaults_to_empty_object() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"functionCall": {"name": "search"}}]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        match &response.message.parts[0] {
            MessagePart::ToolCall { input, .. } => {
                assert_eq!(input, &serde_json::json!({}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn build_response_multiple_text_parts_preserve_order() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [
                    {"text": "hello"},
                    {"text": " world"}
                ]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.message.parts.len(), 2);
        assert_eq!(response.message.text_content(), "hello world");
    }

    #[test]
    fn build_response_partial_usage_with_only_input() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "hi"}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 99}
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(response.usage.expect("usage").input_tokens, 99);
        assert_eq!(response.usage.expect("usage").output_tokens, 0);
    }

    #[test]
    fn gemini_strict_tightens_parameters() {
        let msgs = vec![Message::user("hi")];
        let tools = vec![ToolSchema {
            tool: "echo".into(),
            description: "Echo".into(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"msg": {"type": "string"}}
            }),
        }];
        let body = build_request_body(
            &msgs,
            None,
            Some(&tools),
            None,
            &ToolConstraint::Strict,
            false,
            None,
        );

        let decls = body["tools"][0]["functionDeclarations"].as_array().unwrap();
        assert_eq!(decls.len(), 1);
        let params = &decls[0]["parameters"];
        assert_eq!(params["additionalProperties"], false);
        let required = params["required"].as_array().unwrap();
        assert_eq!(required.len(), 1);
        assert_eq!(required[0], "msg");
    }

    #[test]
    fn gemini_none_constraint_unchanged_shape() {
        // Default None: tools emitted as before (no tightening).
        let msgs = vec![Message::user("hi")];
        let tools = vec![ToolSchema {
            tool: "echo".into(),
            description: "Echo".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }];
        let body = build_request_body(
            &msgs,
            None,
            Some(&tools),
            None,
            &ToolConstraint::None,
            false,
            None,
        );

        let decls = body["tools"][0]["functionDeclarations"].as_array().unwrap();
        assert_eq!(
            decls[0]["parameters"],
            serde_json::json!({"type": "object"})
        );
        assert!(decls[0]["parameters"].get("additionalProperties").is_none());
    }

    #[test]
    fn gemini_strict_suppressed_when_response_format_set() {
        // With response_format set, the generationConfig path runs, tools
        // are absent, no tightening.
        let msgs = vec![Message::user("hi")];
        let caller_tool = ToolSchema {
            tool: "read".into(),
            description: "Read".into(),
            input_schema: serde_json::json!({"type": "object"}),
        };
        let rf =
            crate::structured::ResponseFormat::new("result", serde_json::json!({"type": "object"}));
        let body = build_request_body(
            &msgs,
            None,
            Some(&[caller_tool]),
            Some(&rf),
            &ToolConstraint::Strict,
            false,
            None,
        );

        assert!(
            body.get("tools").is_none(),
            "tools must be suppressed when response_format is set"
        );
        assert!(body.get("generationConfig").is_some());
    }

    #[test]
    fn gemini_strict_does_not_emit_tool_config() {
        let msgs = vec![Message::user("hi")];
        let tools = vec![ToolSchema {
            tool: "echo".into(),
            description: "Echo".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }];
        let body = build_request_body(
            &msgs,
            None,
            Some(&tools),
            None,
            &ToolConstraint::Strict,
            false,
            None,
        );

        assert!(
            body.get("toolConfig").is_none(),
            "toolConfig must not appear under Strict"
        );
    }

    fn system_role_msg(text: &str) -> Message {
        Message::new(Role::System, vec![MessagePart::text(text)])
    }

    #[test]
    fn request_body_system_role_folded_into_system_instruction() {
        // An inline Role::System message must NOT appear in `contents`; its
        // text must be folded into the top-level `systemInstruction` field.
        let msgs = vec![
            Message::user("hello"),
            system_role_msg("stay on task"),
            Message::assistant("working"),
        ];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);

        let contents = body["contents"].as_array().expect("contents is an array");
        assert_eq!(contents.len(), 2, "system-role message is filtered out");
        for c in contents {
            assert_ne!(
                c["role"].as_str().unwrap_or(""),
                "system",
                "no inline system-role entry should be emitted"
            );
        }
        let sys_text = body["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .expect("systemInstruction.parts[0].text is a string");
        assert_eq!(sys_text, "stay on task");
    }

    #[test]
    fn request_body_system_role_merges_with_caller_system() {
        let msgs = vec![Message::user("hi"), system_role_msg("reminder")];
        let body = build_request_body(
            &msgs,
            Some("be brief"),
            None,
            None,
            &ToolConstraint::None,
            false,
            None,
        );

        let sys_text = body["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .expect("systemInstruction.parts[0].text is a string");
        assert!(
            sys_text.starts_with("be brief"),
            "caller system prompt comes first: got {sys_text:?}"
        );
        assert!(
            sys_text.contains("reminder"),
            "folded text is appended: got {sys_text:?}"
        );
        assert!(
            sys_text.contains('\n'),
            "caller prompt and folded text are newline-separated: got {sys_text:?}"
        );
    }

    #[test]
    fn request_body_system_role_preserves_message_order() {
        let msgs = vec![
            Message::user("first"),
            system_role_msg("mid reminder"),
            Message::assistant("second"),
            Message::user("third"),
        ];
        let body = build_request_body(&msgs, None, None, None, &ToolConstraint::None, false, None);
        let contents = body["contents"].as_array().expect("contents is an array");
        let roles: Vec<&str> = contents
            .iter()
            .map(|c| c["role"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(roles, vec!["user", "model", "user"]);
        assert_eq!(contents[0]["parts"][0]["text"], "first");
        assert_eq!(contents[2]["parts"][0]["text"], "third");
    }

    #[test]
    fn emitter_multiple_function_calls_per_chunk() {
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"functionCall": {"name": "search", "args": {"q": "rust"}}},
                        {"functionCall": {"name": "write", "args": {"path": "/tmp"}}}
                    ]
                }
            }]
        }));
        let events = em.drain();

        let tool_starts: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::PartStart(PartStart {
                    index,
                    part: Some(MessagePart::ToolCall { name, .. }),
                }) => Some((*index, name.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            tool_starts.len(),
            2,
            "both function calls must emit PartStart"
        );
        assert_eq!(tool_starts[0].1, "search");
        assert_eq!(tool_starts[1].1, "write");
        assert_ne!(
            tool_starts[0].0, tool_starts[1].0,
            "each tool call must get a distinct index"
        );

        let stops = events
            .iter()
            .filter(|e| matches!(e, StreamEvent::PartStop { .. }))
            .count();
        assert_eq!(stops, 2, "each tool call must emit its own PartStop");
    }

    #[test]
    fn emitter_mixed_text_tool_text_preserves_order() {
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "before"},
                        {"functionCall": {"name": "search", "args": {"q": "rust"}}},
                        {"text": "after"}
                    ]
                }
            }]
        }));
        let events = em.drain();

        let event_types: Vec<&str> = events
            .iter()
            .map(|e| match e {
                StreamEvent::PartStart(p) => {
                    if p.part
                        .as_ref()
                        .is_some_and(crate::message::MessagePart::is_tool_call)
                    {
                        "tool_start"
                    } else {
                        "text_start"
                    }
                }
                StreamEvent::IndexedDelta(IndexedDelta {
                    delta: DeltaPart::Text { .. },
                    ..
                }) => "text_delta",
                StreamEvent::IndexedDelta(IndexedDelta {
                    delta: DeltaPart::InputJson { .. },
                    ..
                }) => "json_delta",
                StreamEvent::PartStop { .. } => "stop",
                _ => "other",
            })
            .collect();

        let text_delta_pos = event_types
            .iter()
            .position(|t| *t == "text_delta")
            .expect("text delta");
        let tool_start_pos = event_types
            .iter()
            .position(|t| *t == "tool_start")
            .expect("tool start");
        let json_delta_pos = event_types
            .iter()
            .position(|t| *t == "json_delta")
            .expect("json delta");
        let second_text_pos = event_types
            .iter()
            .rposition(|t| *t == "text_delta")
            .expect("second text delta");

        assert!(
            text_delta_pos < tool_start_pos,
            "first text must come before tool call"
        );
        assert!(
            tool_start_pos < json_delta_pos,
            "tool PartStart must come before InputJson"
        );
        assert!(
            json_delta_pos < second_text_pos,
            "tool call must come before second text"
        );
    }

    #[test]
    fn emitter_finish_closes_open_tool_part() {
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{"functionCall": {"name": "search", "args": {"q": "rust"}}}]
                }
            }]
        }));
        em.drain();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}]
        }));
        let events = em.drain();

        let has_message_delta = events.iter().any(|e| {
            matches!(
                e,
                StreamEvent::MessageDelta(MessageDelta {
                    delta: MessageDeltaPayload {
                        stop_reason: Some(_),
                    },
                    ..
                })
            )
        });
        assert!(has_message_delta, "finish must emit a MessageDelta");
    }

    #[test]
    fn emitter_finish_extracts_usage_metadata() {
        let mut em = StreamEmitter::default();
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "hi"}]}
            }]
        }));
        em.drain();
        em.process_chunk(&serde_json::json!({
            "candidates": [{"finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 42,
                "candidatesTokenCount": 7,
                "thoughtsTokenCount": 5
            }
        }));
        let events = em.drain();

        let usage = events.iter().find_map(|e| match e {
            StreamEvent::MessageDelta(MessageDelta { usage: Some(u), .. }) => Some(*u),
            _ => None,
        });
        let usage = usage.expect("finish must include Usage from usageMetadata");
        assert_eq!(usage.input_tokens, 42);
        assert_eq!(usage.output_tokens, 12);
    }

    #[test]
    fn request_body_omits_tools_for_empty_slice() {
        let body = build_request_body(
            &[crate::message::Message::user("hi")],
            None,
            Some(&[]),
            None,
            &ToolConstraint::None,
            false,
            None,
        );
        assert!(
            body.get("tools").is_none(),
            "an empty tool list must be omitted, not sent as []; got {}",
            body.get("tools").unwrap_or(&serde_json::Value::Null)
        );
    }

    #[test]
    fn generate_url_has_no_double_slash_for_trailing_slash_base() {
        let bare = GeminiClient::builder()
            .with_api_key("k")
            .with_base_url("https://api.example.com")
            .build()
            .expect("client builds");
        let slashed = GeminiClient::builder()
            .with_api_key("k")
            .with_base_url("https://api.example.com/")
            .build()
            .expect("client builds");
        assert_eq!(
            slashed.generate_url(),
            bare.generate_url(),
            "a trailing-slash base URL must join to the same request URL as the bare one"
        );
    }

    #[test]
    fn build_response_excludes_thought_summaries() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "internal plan", "thought": true},
                        {"text": "answer"}
                    ]
                },
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(
            response.message.text_content(),
            "answer",
            "thought parts must not surface as visible text on the non-streaming path"
        );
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

        let mut builder = GeminiClient::builder()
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
            default_alone.contains("\"thinkingBudget\":8192"),
            "an unset per-request effort leaves the client default budget on the wire: {default_alone}"
        );
        let overridden = captured_effort_body(
            Some(crate::structured::ThinkingEffort::Medium),
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::High),
        )
        .await;
        assert!(
            overridden.contains("\"thinkingBudget\":16384")
                && !overridden.contains("\"thinkingBudget\":8192"),
            "the per-request effort wins over the client default budget: {overridden}"
        );
        let no_default = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::High),
        )
        .await;
        assert!(
            no_default.contains("\"thinkingBudget\":16384"),
            "a request effort reaches the wire without any client default: {no_default}"
        );
        let none_overrides = captured_effort_body(
            Some(crate::structured::ThinkingEffort::High),
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::None),
        )
        .await;
        assert!(
            none_overrides.contains("\"thinkingBudget\":0")
                && !none_overrides.contains("\"thinkingBudget\":16384"),
            "the None rung overrides a client default with the provider's own off sentinel: {none_overrides}"
        );
    }

    #[tokio::test]
    async fn the_ladder_s_outer_rungs_reach_the_gemini_wire() {
        let low = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::Low),
        )
        .await;
        assert!(
            low.contains("\"thinkingBudget\":1024"),
            "the Low rung maps to the ladder's 1024 budget: {low}"
        );
        let minimal = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::Minimal),
        )
        .await;
        assert!(
            minimal.contains("\"thinkingBudget\":512"),
            "Minimal budgets the ladder's floor: {minimal}"
        );
        let off = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::None),
        )
        .await;
        assert!(
            off.contains("\"thinkingBudget\":0"),
            "the None rung carries the provider's own off sentinel: {off}"
        );
        let max = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_effort(crate::structured::ThinkingEffort::Max),
        )
        .await;
        assert!(
            max.contains("\"thinkingBudget\":24576"),
            "the Max rung maps to the ladder's 24576 budget: {max}"
        );
    }

    #[tokio::test]
    async fn the_off_sentinel_reaches_a_model_with_no_off_level() {
        let request = captured_effort_body(
            None,
            crate::structured::RequestOptions::new()
                .with_model("gemini-2.5-pro")
                .with_effort(crate::structured::ThinkingEffort::None),
        )
        .await;
        assert!(
            request.contains("/models/gemini-2.5-pro:streamGenerateContent")
                && request.contains("\"thinkingBudget\":0"),
            "the off rung is mapped whatever model the request names — whether that model accepts 0 is the provider's to answer: {request}"
        );
    }

    #[test]
    fn supports_model_override_is_the_honest_true() {
        let client = GeminiClient::builder()
            .with_api_key("k")
            .with_base_url("https://api.example.com")
            .build()
            .expect("client builds");
        assert!(
            client.supports_model_override(),
            "the wire builds the URL around the model a request names"
        );
    }

    #[tokio::test]
    async fn request_model_override_replaces_the_url_model_on_stream() {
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

        let client = GeminiClient::builder()
            .with_api_key("k")
            .with_base_url(format!("http://{addr}"))
            .build()
            .unwrap();
        let options = crate::structured::RequestOptions::new().with_model("override-model");
        let mut stream =
            client.stream_messages_with_options(&crate::api::StreamRequest::new(vec![]), options);
        let _ = stream.next().await;
        let request = server.await.unwrap();
        let request_line = request.lines().next().unwrap_or_default();
        assert!(
            request_line.contains("/models/override-model:streamGenerateContent"),
            "the streaming URL must honor the per-request model override: {request_line}"
        );
    }

    #[tokio::test]
    async fn request_model_override_replaces_the_url_model() {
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

        let client = GeminiClient::builder()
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
        let request_line = request.lines().next().unwrap_or_default();
        assert!(
            request_line.contains("/models/override-model:generateContent"),
            "Gemini carries the model in the URL; the override must replace it: {request_line}"
        );
    }

    #[tokio::test]
    async fn sse_data_line_without_space_is_parsed() {
        let chunk = "data:{\"candidates\":[]}\n\n";
        let stream = futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>(chunk.to_string().into())]);
        let mut reader = SseReader {
            bytes: Box::pin(stream),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let parsed = reader
            .next_gemini_data(|_| {})
            .await
            .expect("reader must not err");
        assert!(
            parsed.is_some(),
            "spec-legal 'data:' line must yield the payload, not be skipped"
        );
    }

    #[test]
    fn emitter_function_call_without_args_defaults_to_empty_object() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"functionCall": {"name": "ping"}}]}}]
        }));
        let events = em.drain();
        let start = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::PartStart(ps) => Some(ps),
                _ => None,
            })
            .expect("PartStart");
        match &start.part {
            Some(MessagePart::ToolCall { input, .. }) => assert_eq!(
                *input,
                serde_json::json!({}),
                "a parameterless function call must carry an empty object, matching build_response's default"
            ),
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn emitter_function_call_without_args_emits_empty_object_json_delta() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"functionCall": {"name": "ping"}}]}}]
        }));
        let events = em.drain();
        let delta = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::IndexedDelta(IndexedDelta {
                    delta: DeltaPart::InputJson { partial_json },
                    ..
                }) => Some(partial_json.clone()),
                _ => None,
            })
            .expect("InputJson delta");
        assert_eq!(
            delta, "{}",
            "tool input is assembled from these deltas; a parameterless call must serialize as an empty object, not null"
        );
    }

    #[test]
    fn function_call_with_explicit_null_args_normalizes_to_empty_object() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"functionCall": {"name": "ping", "args": null}}]},
                "finishReason": "STOP"
            }]
        });
        let non_streamed = GeminiClient::build_response(&raw);
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&raw);
        let streamed = em
            .drain()
            .iter()
            .find_map(|e| match e {
                StreamEvent::PartStart(PartStart {
                    part: Some(MessagePart::ToolCall { input, .. }),
                    ..
                }) => Some(input.clone()),
                _ => None,
            })
            .expect("PartStart");
        assert_eq!(
            streamed,
            serde_json::json!({}),
            "an explicit null means no arguments; the streamed path must hand executors an object"
        );
        match &non_streamed.message.parts[0] {
            MessagePart::ToolCall { input, .. } => assert_eq!(
                input,
                &serde_json::json!({}),
                "an explicit null must normalize to an empty object, matching the streamed path"
            ),
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn build_response_non_object_args_pass_through_verbatim() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"functionCall": {"name": "ping", "args": [1, 2]}}]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&raw);
        let streamed = em
            .drain()
            .iter()
            .find_map(|e| match e {
                StreamEvent::PartStart(PartStart {
                    part: Some(MessagePart::ToolCall { input, .. }),
                    ..
                }) => Some(input.clone()),
                _ => None,
            })
            .expect("PartStart");
        match &response.message.parts[0] {
            MessagePart::ToolCall { input, .. } => {
                assert_eq!(
                    input,
                    &serde_json::json!([1, 2]),
                    "only absent and null args normalize; a malformed non-object value stays visible"
                );
                assert_eq!(
                    &streamed, input,
                    "a non-object args value must pass through identically on both paths"
                );
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn build_response_all_thought_parts_leave_text_empty() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "internal plan", "thought": true}]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(
            response.message.text_content(),
            "",
            "a response made only of thought parts must yield no visible text"
        );
    }

    #[test]
    fn build_response_explicit_false_thought_flag_keeps_text() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "answer", "thought": false}]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(
            response.message.text_content(),
            "answer",
            "an explicit thought: false marks visible text and must be kept"
        );
    }

    #[test]
    fn build_response_non_bool_thought_flag_keeps_text() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "answer", "thought": "yes"}]},
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        assert_eq!(
            response.message.text_content(),
            "answer",
            "a non-boolean thought value is not a thought marker on the streaming path either"
        );
    }

    #[tokio::test]
    async fn bare_data_line_is_skipped_and_next_chunk_parses() {
        let chunk = "data:\n\ndata:{\"candidates\":[]}\n\n";
        let stream = futures::stream::iter(vec![Ok::<Vec<u8>, ApiError>(chunk.to_string().into())]);
        let mut reader = SseReader {
            bytes: Box::pin(stream),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let parsed = reader
            .next_gemini_data(|_| {})
            .await
            .expect("reader must not err");
        assert_eq!(
            parsed,
            Some(serde_json::json!({"candidates": []})),
            "an empty data payload is skipped inside the reader; the next chunk still parses"
        );
    }

    #[test]
    fn listing_entries_strip_resource_paths_and_fold_disclosed_limits() {
        let doc = serde_json::json!({
            "models": [
                {
                    "name": "models/gemini-2.5-pro",
                    "displayName": "Gemini 2.5 Pro",
                    "inputTokenLimit": 1_048_576,
                    "supportedGenerationMethods": ["generateContent"]
                },
                {
                    "name": "models/undisclosed-model",
                    "displayName": "Quiet Model"
                },
                {
                    "name": "models/gemini-embedding-001",
                    "displayName": "Embeddings Only",
                    "supportedGenerationMethods": ["embedContent"]
                }
            ]
        });
        let models = GeminiClient::parse_models(&doc).expect("catalog parses");
        assert_eq!(
            models.len(),
            2,
            "the entry whose methods explicitly exclude generateContent is skipped"
        );
        assert!(
            models.iter().all(|m| m.id != "gemini-embedding-001"),
            "an id this client could never call must not ride the listing"
        );
        assert_eq!(
            models[0].id, "gemini-2.5-pro",
            "the resource path is stripped to the id generateContent wants"
        );
        assert_eq!(models[0].display_name.as_deref(), Some("Gemini 2.5 Pro"));
        assert_eq!(
            models[0].metadata.context_window,
            Some(1_048_576),
            "the provider's own inputTokenLimit is the window"
        );
        assert_eq!(
            models[0].metadata.capabilities.tool_calling,
            Some(true),
            "curated capabilities fill where the listing is silent"
        );
        assert_eq!(
            models[0].metadata.source,
            crate::api::probe::MetadataSource::DisclosedAndCurated,
            "the provenance names the disclosure and the table"
        );
        assert_eq!(
            models[1].metadata,
            crate::api::probe::ModelMetadata::unreported(),
            "no disclosure, no table row: unreported"
        );
    }

    #[tokio::test]
    async fn the_gemini_listing_carries_the_api_key_and_the_ping_follows_it() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut requests = Vec::new();
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                requests.push(String::from_utf8_lossy(&buf[..n]).into_owned());
                let body = r#"{"models":[{"name":"models/gemini-2.5-pro","displayName":"Gemini 2.5 Pro","inputTokenLimit":1048576}]}"#;
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                );
                drop(sock.write_all(head.as_bytes()).await);
                drop(sock.write_all(body.as_bytes()).await);
            }
            requests
        });

        let client = GeminiClient::builder()
            .with_api_key("g-key")
            .with_base_url(format!("http://{addr}/v1beta"))
            .build()
            .unwrap();
        let models = client
            .list_models()
            .await
            .expect("the catalog arrives through the api-key header");
        assert_eq!(models[0].id, "gemini-2.5-pro");
        assert_eq!(models[0].metadata.context_window, Some(1_048_576));

        let report = client
            .ping()
            .await
            .expect("the same route answers the ping");
        assert_eq!(report.rate_limit, None, "this answer sent no quota headers");

        let requests = server.await.unwrap();
        for request in requests {
            assert!(
                request.contains("GET /v1beta/models"),
                "the catalog route: {request}"
            );
            assert!(
                request.contains("x-goog-api-key: g-key"),
                "the key rides the probe exactly as on a generation call: {request}"
            );
        }
    }

    #[tokio::test]
    async fn the_gemini_listing_rejects_an_oversized_body() {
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
                r#"{{"models":[{{"name":"models/oversized","displayName":"{oversized}"}}]}}"#
            );
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            drop(sock.write_all(head.as_bytes()).await);
            drop(sock.write_all(body.as_bytes()).await);
        });

        let client = GeminiClient::builder()
            .with_api_key("g-key")
            .with_base_url(format!("http://{addr}/v1beta"))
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
    async fn the_gemini_listing_answers_page_one_and_stops() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn({
            async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let _n = sock.read(&mut buf).await.unwrap_or(0);
                let body = r#"{"models":[{"name":"models/gemini-2.5-pro","inputTokenLimit":1048576},{"name":"models/gemini-2.5-flash","inputTokenLimit":1048576}],"nextPageToken":"page-2-token"}"#;
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                );
                drop(sock.write_all(head.as_bytes()).await);
                drop(sock.write_all(body.as_bytes()).await);
                drop(sock);
                // Did a second request (the continuation page) ever arrive?
                tokio::time::timeout(std::time::Duration::from_millis(250), listener.accept())
                    .await
                    .is_ok()
            }
        });

        let client = GeminiClient::builder()
            .with_api_key("g-key")
            .with_base_url(format!("http://{addr}/v1beta"))
            .build()
            .unwrap();
        let models = client
            .list_models()
            .await
            .expect("a continuation token changes nothing about this page's answer");
        assert_eq!(
            models.len(),
            2,
            "the first page is served whole, disclosed windows and all"
        );
        assert!(
            !server.await.unwrap(),
            "page-1-only is the documented bound of the listing surface — \
             a `nextPageToken` must not silently become a second request"
        );
    }

    #[test]
    fn provider_tools_spell_as_one_google_search_entry() {
        use crate::tool::provider::ProviderToolDefinition;
        assert_eq!(
            encode_provider_tools(&[
                ProviderToolDefinition::new("google_search").with_name("web"),
                ProviderToolDefinition::new("google_search")
                    .with_config(serde_json::json!({ "excludeDomains": ["example.com"] })),
            ])
            .unwrap(),
            vec![
                serde_json::json!({ "googleSearch": {} }),
                serde_json::json!({ "googleSearch": { "excludeDomains": ["example.com"] } }),
            ],
            "the tool's field wraps its config, a null config an empty object, and a name has no carrier"
        );
        let other = encode_provider_tools(&[ProviderToolDefinition::new("web_search_20250305")])
            .expect_err("a kind this wire cannot spell is refused, never dropped");
        assert!(
            matches!(&other, ApiError::Config(message)
                if message.contains("google_search") && message.contains("web_search_20250305")),
            "{other:?}"
        );
        let unshapely = encode_provider_tools(&[
            ProviderToolDefinition::new("google_search").with_config(serde_json::json!(2))
        ])
        .expect_err("a config that is not an object cannot ride inside the tool's object");
        assert!(
            matches!(&unshapely, ApiError::Config(message) if message.contains("not an object")),
            "{unshapely:?}"
        );
    }

    #[test]
    fn provider_tools_stand_beside_the_function_declarations() {
        let google = encode_provider_tools(&[crate::tool::provider::ProviderToolDefinition::new(
            "google_search",
        )])
        .unwrap();
        let msgs = vec![Message::user("search for it")];
        let tools = vec![ToolSchema {
            tool: "echo".into(),
            description: "Echo".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }];
        let mut body = build_request_body(
            &msgs,
            None,
            Some(&tools),
            None,
            &ToolConstraint::None,
            false,
            None,
        );
        crate::provider::append_provider_tools(&mut body, &google);
        assert_eq!(
            body["tools"],
            serde_json::json!([
                { "functionDeclarations": [{ "name": "echo", "description": "Echo", "parameters": {"type": "object"} }] },
                { "googleSearch": {} },
            ]),
            "one kind of tool per entry, the server tool after the client's"
        );
        let format = crate::structured::ResponseFormat {
            name: "answer".into(),
            schema: serde_json::json!({"type": "object"}),
            strict: false,
        };
        let mut body = build_request_body(
            &msgs,
            None,
            Some(&tools),
            Some(&format),
            &ToolConstraint::None,
            false,
            None,
        );
        crate::provider::append_provider_tools(&mut body, &google);
        assert_eq!(
            body["tools"],
            serde_json::json!([{ "googleSearch": {} }]),
            "structured output suppresses the function declarations, not the server tool"
        );
    }

    #[test]
    fn a_provider_event_is_dropped_on_the_gemini_wire_whatever_its_provider() {
        let message = Message::new(
            Role::Assistant,
            vec![
                MessagePart::provider_event(
                    "gemini",
                    "grounding_metadata",
                    serde_json::json!({ "webSearchQueries": ["rust"] }),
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
            convert_message(&message),
            serde_json::json!({ "role": "model", "parts": [{ "text": "an answer" }] }),
            "the API asks for no such block back; the events stay in the history for the host"
        );
    }

    #[test]
    fn grounding_metadata_becomes_a_provider_event_after_the_parts() {
        let grounding = serde_json::json!({
            "webSearchQueries": ["rust language"],
            "groundingChunks": [{ "web": { "uri": "https://rust-lang.org", "title": "Rust" } }],
        });
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "Rust is a language."}]},
                "groundingMetadata": grounding,
                "finishReason": "STOP"
            }]
        });
        let response = GeminiClient::build_response(&raw);
        let parts = &response.message.parts;
        assert_eq!(parts.len(), 2);
        assert!(parts[0].is_text());
        assert_eq!(
            parts[1].as_provider_event().map(|(provider, kind, data)| (
                provider,
                kind,
                data.clone()
            )),
            Some((
                "gemini",
                "grounding_metadata",
                serde_json::json!({
                    "webSearchQueries": ["rust language"],
                    "groundingChunks": [{ "web": { "uri": "https://rust-lang.org", "title": "Rust" } }],
                })
            )),
            "the object rides verbatim after the text"
        );
        assert!(response.message.tool_call_parts().is_empty());
    }

    #[test]
    fn a_streamed_grounding_object_closes_the_text_and_lands_whole() {
        let mut em = StreamEmitter::default();
        em.started = true;
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "Rust is a language."}]}}]
        }));
        em.drain();
        let grounding = serde_json::json!({ "webSearchQueries": ["rust language"] });
        em.process_chunk(&serde_json::json!({
            "candidates": [{"groundingMetadata": grounding, "finishReason": "STOP"}]
        }));
        let events = em.drain();
        let kinds: Vec<&str> = events
            .iter()
            .map(|event| match event {
                StreamEvent::PartStop { .. } => "stop",
                StreamEvent::PartStart(_) => "start",
                StreamEvent::IndexedDelta(_) => "delta",
                StreamEvent::MessageStop => "message_stop",
                StreamEvent::MessageDelta(_) => "message_delta",
                _ => "other",
            })
            .collect();
        assert_eq!(
            kinds,
            ["stop", "start", "stop", "message_delta"],
            "text closed, event opened and closed, then the terminal delta: {events:?}"
        );
        let StreamEvent::PartStart(start) = &events[1] else {
            panic!("the grounding opens a part: {events:?}");
        };
        assert_eq!(
            start
                .part
                .as_ref()
                .and_then(MessagePart::as_provider_event)
                .map(|(provider, kind, data)| (provider, kind, data.clone())),
            Some(("gemini", "grounding_metadata", grounding)),
            "the whole object rides the start"
        );
        let mut accumulated = crate::stream::StreamAccumulator::new();
        for event in &events {
            accumulated.process(event).unwrap();
        }
        for event in &em.finish().unwrap() {
            accumulated.process(event).unwrap();
        }
        let parts = accumulated.build().parts;
        assert_eq!(
            parts.len(),
            1,
            "the event alone in this stretch of stream: {parts:?}"
        );
        assert!(parts[0].as_provider_event().is_some());
    }

    #[test]
    fn a_second_grounding_chunk_lands_as_its_own_part() {
        let mut em = StreamEmitter::default();
        em.started = true;
        let first = serde_json::json!({ "webSearchQueries": ["rust 1.90"] });
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "Rust 1.90 is out."}]}}]
        }));
        em.process_chunk(&serde_json::json!({ "candidates": [{ "groundingMetadata": first }] }));
        let second = serde_json::json!({ "webSearchQueries": ["rust release notes"] });
        em.process_chunk(&serde_json::json!({
            "candidates": [{
                "content": {"parts": [{"text": "See the release notes."}]},
                "groundingMetadata": second
            }]
        }));
        em.process_chunk(&serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}]
        }));
        let mut events = em.drain();
        events.extend(em.finish().unwrap());
        let mut accumulated = crate::stream::StreamAccumulator::new();
        for event in &events {
            accumulated.process(event).unwrap();
        }
        let parts = accumulated.build().parts;
        let events: Vec<(&str, &serde_json::Value)> = parts
            .iter()
            .filter_map(|part| part.as_provider_event().map(|(_, kind, data)| (kind, data)))
            .collect();
        assert_eq!(
            events.len(),
            2,
            "one part per chunk that carried grounding: {parts:?}"
        );
        assert_eq!(events[0], ("grounding_metadata", &first));
        assert_eq!(events[1], ("grounding_metadata", &second));
    }
}
