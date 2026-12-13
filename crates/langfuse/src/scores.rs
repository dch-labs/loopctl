//! Score payloads on traces.
//!
//! The score *definitions* live with the rest of the mapping surface
//! ([`metrics_to_scores`]); this module
//! owns only the wire shape — one ingestion envelope per score, keyed to a
//! trace id, numeric or categorical.

use serde_json::{Value, json};

use crate::ingest;
use crate::mapping::{LangfuseScore, metrics_to_scores};

/// Envelopes for one trace's standard score set.
///
/// Maps every score [`metrics_to_scores`] derives onto its own
/// envelope: called on run close when the layer carries a metrics
/// source, and by hosts exporting manually through the guard.
#[must_use]
pub fn score_events(trace_id: &str, metrics: &loopctl::metrics::AgentMetrics) -> Vec<Value> {
    metrics_to_scores(metrics)
        .into_iter()
        .map(|score| score_event(trace_id, &score))
        .collect()
}

/// Bodies for one trace's standard score set, each shaped for one
/// request to the scores API.
///
/// The [`OpenTelemetry`](crate::TraceRoute::OpenTelemetry) trace route's
/// wire shape. That API takes one score per request, a categorical score
/// as its label in `value` under the `CATEGORICAL` discriminator — the
/// batch event's shape, and the only one the scores API stores: a body
/// naming `stringValue` instead is refused with a 400, measured on a v4
/// server — and a numeric score stating its `dataType` too, so a reader
/// never infers it. No event id and no source ride along: the API mints
/// the score's own id and records the source itself.
#[must_use]
pub fn score_bodies(trace_id: &str, metrics: &loopctl::metrics::AgentMetrics) -> Vec<Value> {
    metrics_to_scores(metrics)
        .into_iter()
        .map(|score| score_body(trace_id, &score))
        .collect()
}

/// Envelopes carrying those bodies through the flusher to the scores API.
pub(crate) fn score_requests(
    trace_id: &str,
    metrics: &loopctl::metrics::AgentMetrics,
) -> Vec<Value> {
    score_bodies(trace_id, metrics)
        .into_iter()
        .map(|body| ingest::score_envelope(&body))
        .collect()
}

/// One scores-API request body.
#[must_use]
fn score_body(trace_id: &str, score: &LangfuseScore) -> Value {
    let mut body = json!({
        "traceId": trace_id,
        "name": score.name,
    });
    if let Some(value) = score.value {
        ingest::set(&mut body, "value", json!(value));
        ingest::set(&mut body, "dataType", json!("NUMERIC"));
    }
    if let Some(text) = &score.string_value {
        ingest::set(&mut body, "value", json!(text));
        ingest::set(&mut body, "dataType", json!("CATEGORICAL"));
    }
    body
}

/// One `score-create` envelope.
///
/// Numeric scores carry `value` directly. A categorical score carries its
/// **label** in `value` under `dataType: "CATEGORICAL"`: the server's schema
/// discriminates on `dataType`, and a numeric `value` under that discriminator
/// is refused with a per-entry 400 (`expected string` at `body.value`) rather
/// than stored. The server derives `stringValue` from the label, so only
/// `value` is sent.
#[must_use]
pub fn score_event(trace_id: &str, score: &LangfuseScore) -> Value {
    let mut body = json!({
        "id": uuid::Uuid::new_v4().to_string(),
        "traceId": trace_id,
        "name": score.name,
        "source": "API",
    });
    if let Some(value) = score.value {
        ingest::set(&mut body, "value", json!(value));
    }
    if let Some(text) = &score.string_value {
        ingest::set(&mut body, "value", json!(text));
        ingest::set(&mut body, "dataType", json!("CATEGORICAL"));
    }
    ingest::envelope("score-create", &body)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::missing_panics_doc
    )]

    use loopctl::metrics::AgentMetrics;

    use super::*;

    #[test]
    fn score_event_shapes_numeric_and_categorical() {
        let mut metrics = AgentMetrics {
            run_success: true,
            ..AgentMetrics::default()
        };
        metrics.tokens.input = 10;
        let events = score_events("trace-1", &metrics);
        let numeric = events
            .iter()
            .find(|e| e["body"]["name"] == "input_tokens")
            .expect("input_tokens");
        assert_eq!(numeric["type"], "score-create");
        assert!(
            numeric["body"]["id"].is_string(),
            "a score body without its own id is accepted by the server and never stored"
        );
        assert_eq!(numeric["body"]["traceId"], "trace-1");
        assert_eq!(numeric["body"]["value"], 10.0);
        let categorical = events
            .iter()
            .find(|e| e["body"]["name"] == "outcome")
            .expect("outcome");
        assert_eq!(categorical["body"]["value"], "success");
        assert_eq!(categorical["body"]["dataType"], "CATEGORICAL");
        assert!(
            categorical["body"]["value"].is_string(),
            "a numeric value under dataType CATEGORICAL is refused by the server"
        );
    }

    #[test]
    fn score_bodies_are_one_scores_api_request_each() {
        let mut metrics = AgentMetrics {
            run_success: true,
            ..AgentMetrics::default()
        };
        metrics.tokens.input = 10;
        let hex = "4bf92f3577b34da6a3ce929d0e0e4736";
        let bodies = score_bodies(hex, &metrics);
        let numeric = bodies
            .iter()
            .find(|body| body["name"] == "input_tokens")
            .expect("input_tokens");
        assert_eq!(numeric["traceId"], hex);
        assert_eq!(numeric["value"], 10.0);
        assert_eq!(numeric["dataType"], "NUMERIC");
        assert!(
            numeric.get("id").is_none() && numeric.get("source").is_none(),
            "the scores API mints the id and records the source itself: {numeric}"
        );
        let categorical = bodies
            .iter()
            .find(|body| body["name"] == "outcome")
            .expect("outcome");
        assert_eq!(
            categorical["value"], "success",
            "the label in `value`, the one shape the scores API stores"
        );
        assert_eq!(categorical["dataType"], "CATEGORICAL");
        assert!(
            categorical.get("stringValue").is_none(),
            "`stringValue` is the batch event's spelling, refused by the scores API: \
             {categorical}"
        );
        let requests = score_requests(hex, &metrics);
        assert_eq!(
            requests.len(),
            bodies.len(),
            "one envelope per body, each marked for the scores API"
        );
        assert!(requests.iter().all(ingest::is_score_direct));
    }
}
