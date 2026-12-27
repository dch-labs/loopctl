//! Cassette replay for the Anthropic client.
//!
//! Hermetic: the mock server serves the recorded cloud exchange, the
//! client is built with a dummy key, and replay's byte-exact matching
//! is the assertion — if the request the client builds today differs
//! by one byte from what the real Anthropic API accepted when the
//! cassette was recorded, the request misses and this test fails.

#![cfg(feature = "anthropic")]
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]

use crate::cassette;
use crate::cassette::{CassetteSession, Scenario, client_base_url};
use crate::collect_events;
use futures::StreamExt;
use loopctl::api::ApiClient;

fn scenario() -> Scenario {
    cassette::scenarios()
        .into_iter()
        .find(|s| s.provider == "anthropic" && s.name == "minimal_text")
        .expect("the anthropic minimal_text scenario exists")
}

#[tokio::test]
async fn minimal_text_replays_from_cassette() {
    let scenario = scenario();
    let server = httpmock::MockServer::start_async().await;
    let session = CassetteSession::start(scenario.provider, scenario.name, "", &server).await;
    let client = loopctl::provider::AnthropicClient::builder()
        .with_api_key(cassette::CASSETTE_KEY)
        .with_base_url(client_base_url(scenario.provider, &session.base_url()))
        .with_model(scenario.model)
        .build()
        .unwrap();
    let request = cassette::scenario_request(&scenario);
    let stream = client.stream_messages(&request);
    let mut stream = std::pin::pin!(stream);
    let mut events = Vec::new();
    while let Some(result) = stream.next().await {
        events.push(result.expect("replayed events arrive as recorded"));
    }
    session.finish().await;

    let mut text = String::new();
    let mut message_id = String::new();
    for event in &events {
        match event {
            loopctl::stream::StreamEvent::IndexedDelta(delta) => {
                if let loopctl::stream::DeltaPart::Text { text: chunk } = &delta.delta {
                    text.push_str(chunk);
                }
            }
            loopctl::stream::StreamEvent::MessageStart(start) => {
                message_id = start.message.id.clone();
            }
            _ => {}
        }
    }
    assert_eq!(
        text, "Hello to you.",
        "the accumulated text must reconstruct the recorded response exactly"
    );
    assert_eq!(
        message_id, "msg_cassette_1",
        "the scrubbed placeholder id rides the stream parse — the recording's \
        real id never exists anywhere, and the parse proves it"
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, loopctl::stream::StreamEvent::MessageStop)),
        "the recorded stream ends with MessageStop"
    );
    let usage = events.iter().find_map(|e| match e {
        loopctl::stream::StreamEvent::MessageDelta(md) => md.usage,
        _ => None,
    });
    assert!(
        usage.is_some_and(|u| u.input_tokens > 0 && u.output_tokens > 0),
        "Anthropic reports usage across message_start and message_delta — both \
        halves must reach the terminal MessageDelta"
    );
}

#[tokio::test]
async fn tool_call_lifecycle_replays_from_cassette() {
    let scenario = cassette::scenarios()
        .into_iter()
        .find(|s| s.provider == "anthropic" && s.name == "tool_call_lifecycle")
        .expect("the anthropic tool_call_lifecycle scenario exists");
    let server = httpmock::MockServer::start_async().await;
    let session = CassetteSession::start(scenario.provider, scenario.name, "", &server).await;
    let client = loopctl::provider::AnthropicClient::builder()
        .with_api_key(cassette::CASSETTE_KEY)
        .with_base_url(client_base_url(scenario.provider, &session.base_url()))
        .with_model(scenario.model)
        .build()
        .unwrap();
    let events = collect_events(&client, &scenario).await;
    session.finish().await;

    let mut tool_input = String::new();
    for event in &events {
        if let loopctl::stream::StreamEvent::IndexedDelta(delta) = event {
            match &delta.delta {
                loopctl::stream::DeltaPart::ToolCall { partial_json } => {
                    tool_input.push_str(&partial_json.to_string());
                }
                loopctl::stream::DeltaPart::InputJson { partial_json } => {
                    tool_input.push_str(partial_json);
                }
                _ => {}
            }
        }
    }
    let parsed: serde_json::Value = serde_json::from_str(&tool_input)
        .unwrap_or_else(|e| panic!("the concatenated tool input must parse: {e} ({tool_input})"));
    assert_eq!(
        parsed.get("city").and_then(serde_json::Value::as_str),
        Some("Paris"),
        "the Anthropic input_json_delta fragments must accumulate into the \
        recorded call — a dialect the openai-compat cassettes never exercise"
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, loopctl::stream::StreamEvent::MessageStop)),
        "the recorded stream ends with MessageStop after the tool call"
    );
}

#[tokio::test]
#[ignore = "the cassette lands when a recording attempt actually meets a 429"]
async fn rate_limit_error_replays_from_cassette() {
    let scenario = cassette::scenarios()
        .into_iter()
        .find(|s| s.provider == "anthropic" && s.name == "rate_limit_error")
        .expect("the anthropic rate_limit_error scenario exists");
    let expected_retry_after = cassette::load_interactions(scenario.provider, scenario.name)
        .first()
        .and_then(|interaction| interaction.then.header.as_ref())
        .and_then(|headers| {
            headers
                .iter()
                .find(|pair| pair.name == "retry-after")
                .map(|pair| pair.value.clone())
        })
        .and_then(|value| value.parse::<u64>().ok())
        .map(std::time::Duration::from_secs);

    let server = httpmock::MockServer::start_async().await;
    let session = CassetteSession::start(scenario.provider, scenario.name, "", &server).await;
    let client = loopctl::provider::AnthropicClient::builder()
        .with_api_key(cassette::CASSETTE_KEY)
        .with_base_url(client_base_url(scenario.provider, &session.base_url()))
        .with_model(scenario.model)
        .build()
        .unwrap();
    let request = cassette::scenario_request(&scenario);
    let stream = client.stream_messages(&request);
    let mut stream = std::pin::pin!(stream);
    let mut rate_limit = None;
    while let Some(result) = stream.next().await {
        match result {
            Err(loopctl::api::error::ApiError::RateLimit { retry_after, .. }) => {
                rate_limit = Some(retry_after);
            }
            other => panic!(
                "a replayed 429 must surface as the structured rate-limit error, got {other:?}"
            ),
        }
    }
    session.finish().await;

    assert!(
        rate_limit.is_some(),
        "the replayed rate-limit exchange must reach the caller as the structured error"
    );
    assert_eq!(
        rate_limit.flatten(),
        expected_retry_after,
        "the recorded Retry-After must reach the caller parsed"
    );
}

// The server-tool exchange: the wire's own web search rides the request
// as the cassette recorded it, and the provider's server-tool blocks come
// back as provider events in the order the stream carried them — nothing
// for the loop to dispatch, and the events in the history for the next
// request to replay or the host to read.
#[tokio::test]
async fn server_tool_round_trip_replays_from_cassette() {
    let scenario = cassette::scenarios()
        .into_iter()
        .find(|s| s.provider == "anthropic" && s.name == "server_tool_round_trip")
        .expect("the anthropic server_tool_round_trip scenario exists");
    let server = httpmock::MockServer::start_async().await;
    let session =
        cassette::CassetteSession::start(scenario.provider, scenario.name, "", &server).await;
    let client = loopctl::provider::AnthropicClient::builder()
        .with_api_key(cassette::CASSETTE_KEY)
        .with_base_url(cassette::client_base_url(
            scenario.provider,
            &session.base_url(),
        ))
        .with_model(scenario.model)
        .build()
        .unwrap();
    let request = cassette::scenario_request(&scenario);
    let options = cassette::scenario_options(&scenario);
    let mut stream = std::pin::pin!(client.stream_messages_with_options(&request, options));
    let mut accumulated = loopctl::stream::StreamAccumulator::new();
    while let Some(result) = stream.next().await {
        accumulated
            .process(&result.expect("replayed events arrive as recorded"))
            .expect("every part assembles");
    }
    session.finish().await;
    let message = accumulated.build();
    let kinds: Vec<&str> = message
        .parts
        .iter()
        .filter_map(|part| part.as_provider_event().map(|(_, kind, _)| kind))
        .collect();
    assert_eq!(
        kinds,
        ["server_tool_use", "web_search_tool_result"],
        "the server-tool blocks, in stream order: {:?}",
        message.parts
    );
    let query: &serde_json::Value = &message.parts[0]
        .as_provider_event()
        .expect("the first part is the server tool's use")
        .2["input"]["query"];
    assert_eq!(
        query, "latest stable Rust release",
        "the input streamed as fragments after the start block is assembled into the event, as the recorded answer's query"
    );
    assert!(
        message.text_content().contains("1.90.0"),
        "and the answer is the turn's text: {:?}",
        message.parts
    );
    assert!(
        message.tool_call_parts().is_empty(),
        "a server tool's blocks are nothing for the loop to dispatch"
    );
}
