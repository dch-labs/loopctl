//! Cassette record/replay harness for provider wire contracts.
//!
//! A cassette is a YAML file under `tests/cassettes/<provider>/` holding
//! real HTTP interactions: the exact request bytes a provider accepted
//! and the exact response it returned, recorded through a forwarding
//! proxy during a deliberate live session. Replay registers each
//! recorded interaction as a mock that matches method, path, query,
//! allowlisted headers, and **body bytes** — a request built
//! differently than recorded misses every mock and fails the test.
//! That miss is the outbound-drift guard: the entire point of the
//! harness. Each mock also requires the provider's contract headers to
//! be *present* (never their values) — a client refactor that drops an
//! auth or version header fails replay instead of passing every
//! hermetic test and failing only against the real provider.
//!
//! Recording is a deliberate human act: set `LOOPCTL_CASSETTE=record`
//! plus `LOOPCTL_E2E=1` (and real credentials for non-local providers)
//! and run the record driver in `tests/provider_e2e.rs`. Everything is
//! scrubbed before it touches disk — credentials never enter a file,
//! and generated ids under the known prefixes (`msg_`, `call_`,
//! `cmpl-`, `chatcmpl-`, `resp_`) become deterministic placeholders so
//! replay stays stable across recordings; provider values outside
//! those prefixes ride verbatim — responses are served, never
//! matched. A rate-limit recording cannot be ordered from the
//! provider: the attempt driver runs the request once and the
//! session's gate writes the cassette only when the provider actually
//! answered 429.

#![cfg(feature = "cassette")]
#![allow(
    dead_code,
    unused_imports,
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::redundant_clone
)]

use std::path::{Path, PathBuf};

/// The engine's format, scrubber, scanner, and mode, re-exported so the
/// harness and the crate share one of each (`loopctl::cassette`, behind the
/// `cassette` feature this file is gated on).
pub use loopctl::cassette::format::{CassetteFile, Interaction, Pair, ThenSpec, WhenSpec};
pub use loopctl::cassette::replay::contract_headers as required_replay_headers;
pub use loopctl::cassette::scrub::scrub;
pub use loopctl::cassette::{CASSETTE_KEY, CassetteMode, scan_for_secrets};

/// The recorded mode selected from the environment.
///
/// Unset or unknown values mean replay — recording cannot happen by
/// accident.
pub fn mode_from_env() -> CassetteMode {
    CassetteMode::from_env()
}

use httpmock::{Mock, MockServer, Recording};

/// The base URL a provider client should point at the mock server.
///
/// Each client appends its own endpoint path to its base URL — the
/// OpenAI-compat convention carries `/v1` in the base and Gemini
/// carries `/v1beta`, while Anthropic keeps the bare origin — so the
/// mock's root has to be decorated per provider to reproduce the
/// exact recorded path.
pub fn client_base_url(provider: &str, mock_base_url: &str) -> String {
    match provider {
        "openai-compat" | "openai" | "deepseek" | "grok" => format!("{mock_base_url}/v1"),
        "gemini" => format!("{mock_base_url}/v1beta"),
        "zai" => format!("{mock_base_url}/api/anthropic"),
        _ => mock_base_url.to_string(),
    }
}

/// The on-disk location of one provider scenario's cassette.
///
/// Rooted at this crate's manifest so the path is correct no matter
/// which working directory a test or the record driver runs from.
pub fn cassette_path(provider: &str, scenario: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/cassettes")
        .join(provider)
        .join(format!("{scenario}.yaml"))
}

/// Read and parse a committed cassette.
///
/// # Panics
///
/// Panics when the cassette is missing or unparseable — a scenario
/// wired into CI without its recording is a broken suite, not a skip.
pub fn load_interactions(provider: &str, scenario: &str) -> Vec<Interaction> {
    let path = cassette_path(provider, scenario);
    match CassetteFile::read(&path) {
        Ok(file) => file.interactions,
        Err(error) => panic!(
            "missing or unparseable cassette {path:?} for {provider}/{scenario} — record it first (LOOPCTL_CASSETTE=record LOOPCTL_E2E=1): {error}"
        ),
    }
}

/// One active cassette, replaying or recording against a caller-owned
/// [`MockServer`].
///
/// httpmock's mock and recording handles borrow the server they were
/// created on, so the session borrows it too: create the server, hand
/// it to [`CassetteSession::start`], drive your scenario against
/// [`CassetteSession::base_url`], then [`CassetteSession::finish`] —
/// replay asserts every interaction was consumed exactly once, record
/// scrubs and writes the cassette.
pub struct CassetteSession<'s> {
    server: &'s MockServer,
    mode: CassetteMode,
    provider: String,
    scenario: String,
    mocks: Vec<Mock<'s>>,
    recording: Option<Recording<'s>>,
}

impl<'s> CassetteSession<'s> {
    /// Start the session for one provider scenario.
    ///
    /// Replay (the default) registers every recorded interaction as a
    /// byte-exact mock. Record forwards to `real_base_url` and captures
    /// the exchange — and panics unless the deliberate-act environment
    /// is set (see [`require_deliberate_recording`]).
    ///
    /// # Panics
    ///
    /// Panics in record mode without `LOOPCTL_E2E=1` and the
    /// provider's credentials, and in replay mode when the cassette
    /// cannot be loaded or an interaction cannot be registered.
    pub async fn start(
        provider: &str,
        scenario: &str,
        real_base_url: &str,
        server: &'s MockServer,
    ) -> CassetteSession<'s> {
        match mode_from_env() {
            CassetteMode::Replay => {
                let interactions = load_interactions(provider, scenario);
                let mocks = register_replay_mocks(server, provider, &interactions).await;
                CassetteSession {
                    server,
                    mode: CassetteMode::Replay,
                    provider: provider.to_string(),
                    scenario: scenario.to_string(),
                    mocks,
                    recording: None,
                }
            }
            CassetteMode::Record => {
                require_deliberate_recording(provider, real_base_url);
                server
                    .forward_to_async(real_base_url.to_string(), |rule| {
                        rule.filter(|when| {
                            when.any_request();
                        });
                    })
                    .await;
                let recording = server
                    .record_async(|rule| {
                        rule.record_request_headers(vec!["content-type", "accept"])
                            .filter(|when| {
                                when.any_request();
                            });
                    })
                    .await;
                CassetteSession {
                    server,
                    mode: CassetteMode::Record,
                    provider: provider.to_string(),
                    scenario: scenario.to_string(),
                    mocks: Vec::new(),
                    recording: Some(recording),
                }
            }
        }
    }

    /// The URL scenarios direct provider clients at.
    ///
    /// The mock server's root; per-provider path conventions are
    /// applied by [`client_base_url`] before a client sees it.
    pub fn base_url(&self) -> String {
        self.server.base_url()
    }

    /// Close the session.
    ///
    /// Replay asserts every registered interaction was consumed
    /// exactly once — none skipped, none served twice. Record exports
    /// the captured exchange, scrubs it, and writes the cassette,
    /// returning its path.
    ///
    /// # Panics
    ///
    /// Panics when a replayed interaction was not hit exactly once, or
    /// when the recording cannot be exported or written.
    pub async fn finish(self) -> PathBuf {
        match self.mode {
            CassetteMode::Replay => {
                for mock in &self.mocks {
                    mock.assert();
                }
                cassette_path(&self.provider, &self.scenario)
            }
            CassetteMode::Record => {
                let (provider, scenario, interactions) = self.export_raw().await;
                write_cassette(&provider, &scenario, interactions)
            }
        }
    }

    /// Close the session, writing the cassette only when the provider
    /// actually rate-limited the attempt.
    ///
    /// A rate-limit exchange cannot be ordered from the provider — the
    /// attempt runs, and this gate decides what is true: every recorded
    /// response must be a 429 for the cassette to be written, otherwise
    /// the exchange is dropped and `None` returns, so the scenario's
    /// name never lies about what the file holds. The deliberate-act
    /// gates all ran at [`start`](Self::start); this only refuses to
    /// persist a non-rate-limited exchange.
    ///
    /// In replay mode this is a plain [`finish`](Self::finish): the
    /// gate concerns recording only.
    pub async fn finish_rate_limited(self) -> Option<PathBuf> {
        match self.mode {
            CassetteMode::Replay => Some(self.finish().await),
            CassetteMode::Record => {
                let (provider, scenario, interactions) = self.export_raw().await;
                let rate_limited = interactions
                    .iter()
                    .all(|interaction| interaction.then.status == Some(429));
                if !rate_limited {
                    return None;
                }
                Some(write_cassette(&provider, &scenario, interactions))
            }
        }
    }

    /// Close an error-shaped recording attempt, gating on a real failure.
    ///
    /// The gate mirror of [`finish_rate_limited`](Self::finish_rate_limited)
    /// for error-taxonomy fixtures: a missing-model (or any rejection)
    /// attempt records truth only when the provider actually answered
    /// with an error status. If the provider unexpectedly served the
    /// request, nothing is written — a success masquerading as an error
    /// scenario would teach the taxonomy the wrong table. Replay mode
    /// behaves like [`finish`](Self::finish): the committed error
    /// cassette is consumed exactly once.
    ///
    /// # Panics
    ///
    /// Same panic surface as [`finish`](Self::finish) in replay mode.
    pub async fn finish_errored(self) -> Option<PathBuf> {
        match self.mode {
            CassetteMode::Replay => Some(self.finish().await),
            CassetteMode::Record => {
                let (provider, scenario, interactions) = self.export_raw().await;
                let rejected = interactions
                    .iter()
                    .all(|interaction| interaction.then.status.is_some_and(|s| s >= 400));
                let non_empty = !interactions.is_empty();
                if !non_empty || !rejected {
                    return None;
                }
                Some(write_cassette(&provider, &scenario, interactions))
            }
        }
    }

    /// Export the recording into parsed, unscrubbed interactions.
    ///
    /// The shared front half of every writer: the recording exports
    /// exactly once, parses as a multi-document YAML stream, and hands
    /// the interactions to the caller, which decides what survives.
    async fn export_raw(self) -> (String, String, Vec<Interaction>) {
        let recording = self.recording.expect("record session holds its recording");
        let bytes = recording
            .export_async()
            .await
            .expect("the recording exports")
            .unwrap_or_else(|| {
                panic!(
                    "nothing was recorded for {}/{}",
                    self.provider, self.scenario
                )
            });
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let mut interactions = Vec::new();
        for document in serde_yaml::Deserializer::from_str(&text) {
            let value = serde::Deserialize::deserialize(document)
                .unwrap_or_else(|e| panic!("recorded exchange does not parse: {e}"));
            let interaction: Interaction = serde_yaml::from_value(value)
                .unwrap_or_else(|e| panic!("recorded interaction does not parse: {e}"));
            interactions.push(interaction);
        }
        (self.provider, self.scenario, interactions)
    }
}

/// Scrub a recorded exchange and write it as a cassette.
///
/// The shared back half of every writer: scrub, serialize, create the
/// provider directory, write — returning the cassette's path.
fn write_cassette(provider: &str, scenario: &str, mut interactions: Vec<Interaction>) -> PathBuf {
    scrub(&mut interactions);
    let path = cassette_path(provider, scenario);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap_or_else(|e| panic!("cannot create {parent:?}: {e}"));
    }
    let yaml = serde_yaml::to_string(&interactions)
        .unwrap_or_else(|e| panic!("scrubbed cassette does not serialize: {e}"));
    std::fs::write(&path, yaml).unwrap_or_else(|e| panic!("cannot write {path:?}: {e}"));
    path
}

/// Register every interaction as a byte-exact mock on the server.
///
/// Matching covers method, path, query, the recorded header allowlist,
/// and the full request body — anything else the client sends is
/// ignored, and anything recorded that the client builds differently
/// misses. On top of the recorded bytes, every mock requires the
/// provider's [`required_replay_headers`] to be *present* — a header
/// the wire contract needs is drift too, and its value is deliberately
/// not matched (credentials are never recorded, so presence is the
/// strongest honest assertion available).
///
/// # Panics
///
/// Panics on any interaction carrying a `body_base64` field: a binary
/// body has no registered matcher or served payload, so such an
/// interaction would silently lose the drift guard — refusing it is
/// the only honest replay.
pub async fn register_replay_mocks<'s>(
    server: &'s MockServer,
    provider: &str,
    interactions: &[Interaction],
) -> Vec<Mock<'s>> {
    let required = required_replay_headers(provider).to_vec();
    let mut mocks = Vec::new();
    for interaction in interactions {
        if interaction.when.body_base64.is_some() || interaction.then.body_base64.is_some() {
            panic!(
                "binary cassette bodies (`body_base64`) cannot be replayed — refusing rather than silently dropping the body matcher"
            );
        }
        let when = interaction.when.clone();
        let then = interaction.then.clone();
        let required = required.clone();
        mocks.push(
            server
                .mock_async(move |when_spec, then_spec| {
                    let mut spec = apply_when(when_spec, &when);
                    for name in &required {
                        spec = spec.header_exists(*name);
                    }
                    apply_then(then_spec, &then);
                })
                .await,
        );
    }
    mocks
}

/// Fill one mock's request matcher from a recorded `when` spec.
///
/// Present fields become exact matchers; absent ones are left unset,
/// so the mock matches exactly what was recorded and nothing more.
fn apply_when(mut spec: httpmock::When, when: &WhenSpec) -> httpmock::When {
    if let Some(method) = &when.method {
        spec = spec.method(method.as_str());
    }
    if let Some(path) = &when.path {
        spec = spec.path(path.clone());
    }
    if let Some(pairs) = &when.query_param {
        for pair in pairs {
            spec = spec.query_param(pair.name.clone(), pair.value.clone());
        }
    }
    if let Some(pairs) = &when.header {
        for pair in pairs {
            spec = spec.header(pair.name.clone(), pair.value.clone());
        }
    }
    if let Some(body) = &when.body {
        spec = spec.body(body.clone());
    }
    spec
}

/// Fill one mock's response from a recorded `then` spec.
///
/// Status, allowlisted headers, and body are served exactly as they
/// were scrubbed into the cassette.
fn apply_then(mut spec: httpmock::Then, then: &ThenSpec) -> httpmock::Then {
    if let Some(status) = then.status {
        spec = spec.status(status);
    }
    if let Some(pairs) = &then.header {
        for pair in pairs {
            spec = spec.header(pair.name.clone(), pair.value.clone());
        }
    }
    if let Some(body) = &then.body {
        spec = spec.body(body.clone());
    }
    spec
}

/// Refuse to record unless a human deliberately asked for it.
///
/// Recording needs `LOOPCTL_E2E=1` — the same gate as every live test
/// — plus the provider's real credentials when the upstream is not a
/// local address: a cassette must be produced by the real server, and
/// hitting it with real credentials is not something a test run does
/// by accident.
///
/// The credential crosses the client-to-proxy hop in cleartext, on
/// loopback only, and that is the accepted posture: anyone positioned
/// to sniff loopback traffic is equally positioned to read the key
/// from this process's environment, so the hop adds no exposure the
/// environment variable does not already have, and encrypting it
/// would cost an all-or-nothing TLS mockserver every plain-TCP pin
/// depends on being without.
///
/// # Panics
///
/// Panics when either half of the deliberate-act contract is missing.
pub fn require_deliberate_recording(provider: &str, real_base_url: &str) {
    if std::env::var("LOOPCTL_E2E").as_deref() != Ok("1") {
        panic!(
            "recording is a deliberate human act: set LOOPCTL_E2E=1 (plus the provider credentials) to record {provider}"
        );
    }
    let is_local = ["localhost", "127.0.0.1", "[::1]", "::1"]
        .iter()
        .any(|host| real_base_url.contains(host));
    if is_local {
        return;
    }
    let accepted = match provider {
        "openai-compat" | "openai" => vec!["OPENAI_API_KEY"],
        "anthropic" => vec!["ANTHROPIC_API_KEY"],
        // Each entry accepts the same spellings its record driver and
        // the crate's provider constructors read.
        "gemini" => vec!["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "deepseek" => vec!["DEEPSEEK_API_KEY"],
        "grok" => vec!["XAI_API_KEY", "GROK_API_KEY"],
        "zai" => vec!["ZAI_API_KEY", "ZHIPUAI_API_KEY"],
        other => panic!("unknown cassette provider {other:?}"),
    };
    if !accepted.iter().any(|name| std::env::var(name).is_ok()) {
        panic!(
            "recording {provider} needs {} in the environment — real cassettes come from real servers",
            accepted.join(" or ")
        );
    }
}

/// One scripted provider scenario, shared verbatim by the record
/// driver and the replay suites.
///
/// Replay matches request bytes, so everything that shapes them —
/// model, prompt, tool schema, stream options — is fixed here and used
/// by both sides. Re-recording on a machine without a scenario's model
/// means editing this table and re-recording that provider's corpus.
pub struct Scenario {
    /// The cassette folder: `tests/cassettes/<provider>/`.
    ///
    /// Names the wire dialect, not the vendor — `openai-compat` covers
    /// every OpenAI-compatible endpoint including local Ollama.
    pub provider: &'static str,

    /// The scenario name: the cassette file stem.
    ///
    /// Unique within its provider; the record driver and the replay
    /// suite agree on it through this table.
    pub name: &'static str,

    /// The exact model string sent on the wire.
    ///
    /// Part of the recorded request body, so replay must send the
    /// same string or miss; re-recording with a different model is a
    /// table edit plus a fresh recording.
    pub model: &'static str,

    /// The exact user prompt sent on the wire.
    ///
    /// Fixed for the same byte-stability reason as the model — the
    /// scenario's determinism is what makes replay matching possible.
    pub prompt: &'static str,

    /// Whether the request carries the fixed [`get_weather_tool`].
    ///
    /// Tool-carrying scenarios pin the full tool-call streaming
    /// lifecycle, not just text.
    pub tools: bool,

    /// Whether the request asks the server for streamed usage
    /// (`stream_options.include_usage` on the OpenAI-compat wire).
    ///
    /// A request-body difference like any other: the replay client
    /// sets the same flag the recording did.
    pub stream_usage: bool,

    /// Whether the user message carries [`ONE_PAGE_PDF`] beside the
    /// prompt, as a `Document` part titled `one_page.pdf`.
    ///
    /// Set, the scenario pins — once recorded — the document shape each
    /// PDF-capable wire sends: the `document` block on Anthropic,
    /// `inlineData` on Gemini, the `file` part on OpenAI, as bytes a
    /// provider accepted.
    pub document: bool,
    /// Whether the request carries the wire's own web-search tool, as the
    /// wire spells it: `web_search_20250305` on Anthropic, `google_search`
    /// on Gemini, `web_search` on the OpenAI chat wire.
    ///
    /// A provider tool rides the request's options rather than its body, so
    /// the drivers send it through [`scenario_options`] beside the request;
    /// the definition reaches the body all the same — a server-tool entry,
    /// a `googleSearch` object, a `web_search_options` object — and replay
    /// must match those bytes like any other.
    pub provider_tools: bool,
}

/// A valid one-page PDF (607 bytes) reading "One page PDF for a
/// cassette.", as the base64 a `Document` part carries.
///
/// Small enough to keep a recorded body readable, real enough that a
/// provider's PDF parser extracts its text rather than answering an
/// empty page or an error.
pub const ONE_PAGE_PDF: &str = "JVBERi0xLjQKJeLjz9MKMSAwIG9iago8PCAvVHlwZSAvQ2F0YWxvZyAvUGFnZXMgMiAwIFIgPj4KZW5kb2JqCjIgMCBvYmoKPDwgL1R5cGUgL1BhZ2VzIC9LaWRzIFszIDAgUl0gL0NvdW50IDEgPj4KZW5kb2JqCjMgMCBvYmoKPDwgL1R5cGUgL1BhZ2UgL1BhcmVudCAyIDAgUiAvTWVkaWFCb3ggWzAgMCAyNDAgODBdIC9SZXNvdXJjZXMgPDwgL0ZvbnQgPDwgL0YxIDUgMCBSID4+ID4+IC9Db250ZW50cyA0IDAgUiA+PgplbmRvYmoKNCAwIG9iago8PCAvTGVuZ3RoIDU4ID4+CnN0cmVhbQpCVCAvRjEgMTYgVGYgMjQgMzYgVGQgKE9uZSBwYWdlIFBERiBmb3IgYSBjYXNzZXR0ZS4pIFRqIEVUCmVuZHN0cmVhbQplbmRvYmoKNSAwIG9iago8PCAvVHlwZSAvRm9udCAvU3VidHlwZSAvVHlwZTEgL0Jhc2VGb250IC9IZWx2ZXRpY2EgPj4KZW5kb2JqCnhyZWYKMCA2CjAwMDAwMDAwMDAgNjU1MzUgZiAKMDAwMDAwMDAxNSAwMDAwMCBuIAowMDAwMDAwMDY0IDAwMDAwIG4gCjAwMDAwMDAxMjEgMDAwMDAgbiAKMDAwMDAwMDI0NiAwMDAwMCBuIAowMDAwMDAwMzU0IDAwMDAwIG4gCnRyYWlsZXIKPDwgL1NpemUgNiAvUm9vdCAxIDAgUiA+PgpzdGFydHhyZWYKNDI0CiUlRU9GCg==";

/// The user message a `document` scenario sends.
///
/// The prompt, then the one-page PDF under its title, in part order.
pub fn document_message(prompt: &str) -> loopctl::message::Message {
    use loopctl::message::{Message, MessagePart, Role};
    Message::new(
        Role::User,
        vec![
            MessagePart::text(prompt),
            MessagePart::document_pdf(Some("one_page.pdf"), ONE_PAGE_PDF),
        ],
    )
}

/// The fixed tool every tool-carrying scenario sends.
///
/// One function, one required string property — small enough to keep
/// the recorded bodies readable, real enough to drive the full
/// tool-call streaming lifecycle.
pub fn get_weather_tool() -> loopctl::tool::ToolSchema {
    loopctl::tool::ToolSchema::new(
        "get_weather".to_string(),
        "Get the current weather for a city.".to_string(),
        serde_json::json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" }
            },
            "required": ["city"]
        }),
    )
}

/// The request every cassette driver sends for one scenario.
///
/// The record drivers, the replay driver, the battery, and the per-provider
/// replay suites all build it here and nowhere else, because replay matches
/// request bytes — a driver that assembled the message its own way would
/// miss every recorded interaction. A `document` scenario carries the
/// one-page PDF beside its prompt; a `tools` scenario carries the fixed tool.
pub fn scenario_request(scenario: &Scenario) -> loopctl::api::StreamRequest {
    let message = if scenario.document {
        document_message(scenario.prompt)
    } else {
        loopctl::message::Message::user(scenario.prompt)
    };
    let mut request = loopctl::api::StreamRequest::new(vec![message]);
    if scenario.tools {
        request = request.with_tools(Some(vec![get_weather_tool()]));
    }
    request
}

/// The per-request options every cassette driver sends for one scenario.
///
/// Empty but for a provider-tool scenario, which carries the wire's own
/// web-search definition — the one shape each wire spells, so the recorded
/// body pins it beside the request. Sent through the `*_with_options` entry
/// points together with [`scenario_request`], never instead of it, since a
/// provider tool rides the options while the messages ride the request.
///
/// # Panics
///
/// Panics for a provider-tool scenario on a wire with no web-search spelling.
pub fn scenario_options(scenario: &Scenario) -> loopctl::structured::RequestOptions {
    if !scenario.provider_tools {
        return loopctl::structured::RequestOptions::default();
    }
    use loopctl::tool::provider::ProviderToolDefinition;
    let definition = match scenario.provider {
        "anthropic" => ProviderToolDefinition::new("web_search_20250305").with_name("web_search"),
        "gemini" => ProviderToolDefinition::new("google_search"),
        "openai" => ProviderToolDefinition::new("web_search"),
        other => panic!("no provider tool is spelled for {other:?}"),
    };
    loopctl::structured::RequestOptions::default().with_provider_tools(vec![definition])
}

/// The scenario set the record driver and replay suites share.
///
/// The `openai-compat` scenarios are recorded against a local Ollama
/// (`http://localhost:11434/v1`) — local wire shapes drift the most
/// across server versions, which is exactly what the guard exists for.
/// The `anthropic`, `gemini` and `openai` scenarios record against the
/// real clouds and need credentials; each holds a `document_pdf`
/// scenario, to pin that wire's PDF shape once recorded.
pub fn scenarios() -> Vec<Scenario> {
    vec![
        Scenario {
            provider: "openai-compat",
            name: "minimal_text",
            model: "qwen2.5:7b",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: true,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "openai-compat",
            name: "tool_call_lifecycle",
            model: "qwen3.5:4b",
            prompt: "Use the get_weather tool to check the weather in Paris.",
            tools: true,
            stream_usage: true,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "anthropic",
            name: "server_tool_round_trip",
            model: "claude-sonnet-4-5",
            prompt: "Search the web for the latest stable Rust release and cite the source.",
            tools: false,
            stream_usage: false,
            document: false,
            provider_tools: true,
        },
        Scenario {
            provider: "anthropic",
            name: "minimal_text",
            model: "claude-sonnet-4-5",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: false,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "gemini",
            name: "server_tool_round_trip",
            model: "gemini-3.5-flash",
            prompt: "Search the web for the latest stable Rust release and cite the source.",
            tools: false,
            stream_usage: false,
            document: false,
            provider_tools: true,
        },
        Scenario {
            provider: "gemini",
            name: "minimal_text",
            model: "gemini-3.5-flash",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: false,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "openai",
            name: "server_tool_round_trip",
            model: "gpt-5-search-api",
            prompt: "Search the web for the latest stable Rust release and cite the source.",
            tools: false,
            stream_usage: true,
            document: false,
            provider_tools: true,
        },
        Scenario {
            provider: "openai",
            name: "minimal_text",
            model: "gpt-4.1-mini",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: true,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "openai",
            name: "tool_call_lifecycle",
            model: "gpt-4.1-mini",
            prompt: "Use the get_weather tool to check the weather in Paris.",
            tools: true,
            stream_usage: true,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "openai",
            name: "model_override",
            model: "gpt-4.1-mini",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: true,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "openai",
            name: "rate_limit_error",
            model: "gpt-4.1-mini",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: true,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "anthropic",
            name: "tool_call_lifecycle",
            model: "claude-sonnet-4-5",
            prompt: "Use the get_weather tool to check the weather in Paris.",
            tools: true,
            stream_usage: false,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "anthropic",
            name: "rate_limit_error",
            model: "claude-sonnet-4-5",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: false,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "gemini",
            name: "tool_call_lifecycle",
            model: "gemini-3.5-flash",
            prompt: "Use the get_weather tool to check the weather in Paris.",
            tools: true,
            stream_usage: false,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "gemini",
            name: "rate_limit_error",
            model: "gemini-3.5-flash",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: false,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "deepseek",
            name: "minimal_text",
            model: "deepseek-v4-flash",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: true,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "grok",
            name: "minimal_text",
            model: "grok-4.5",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: true,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "zai",
            name: "minimal_text",
            model: "glm-4.7",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: false,
            document: false,
            provider_tools: false,
        },
        // Local Ollama conformance fixtures: recorded without any cloud
        // credential, so every contract family has ground truth that a
        // contributor can re-record. Each exists to give a family a
        // fixture, not just a request-shape pin.
        Scenario {
            provider: "openai-compat",
            name: "minimal_text_no_usage",
            model: "qwen2.5:7b",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: false,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "openai-compat",
            name: "model_override",
            model: "qwen3.5:2b",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: true,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "openai-compat",
            name: "missing_model_error",
            model: "loopctl-conformance-missing",
            prompt: "Say hello in exactly 3 words.",
            tools: false,
            stream_usage: true,
            document: false,
            provider_tools: false,
        },
        Scenario {
            provider: "anthropic",
            name: "document_pdf",
            model: "claude-sonnet-4-5",
            prompt: "In one short sentence, what does the attached document say?",
            tools: false,
            stream_usage: false,
            document: true,
            provider_tools: false,
        },
        Scenario {
            provider: "gemini",
            name: "document_pdf",
            model: "gemini-3.5-flash",
            prompt: "In one short sentence, what does the attached document say?",
            tools: false,
            stream_usage: false,
            document: true,
            provider_tools: false,
        },
        Scenario {
            provider: "openai",
            name: "document_pdf",
            model: "gpt-4.1-mini",
            prompt: "In one short sentence, what does the attached document say?",
            tools: false,
            stream_usage: true,
            document: true,
            provider_tools: false,
        },
    ]
}
