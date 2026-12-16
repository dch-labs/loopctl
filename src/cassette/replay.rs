//! Replay: the interaction a request replays against, found by bytes, and
//! the response it serves.
//!
//! [`ReplayIndex`] holds a parsed cassette and answers one question —
//! which recorded exchange does this [`TransportRequest`] replay against?
//! — with the harness's matching rules, in memory: the method and path route,
//! every recorded query pair must be present with its recorded value (order
//! and extra pairs aside), every recorded header on the allowlist must match
//! by value, the provider's contract headers must be present (never their
//! values — credentials are never recorded), and the body must match byte
//! for byte. A miss names itself through [`Miss`], so a drifted request is
//! refused by name rather than served the wrong response.

use std::collections::BTreeMap;
use std::fmt;

use crate::transport::{Header, Method, TransportRequest, TransportResponse};

use super::format::{CassetteFile, Interaction, WhenSpec};
use super::scrub::{path_of, query_pairs};

/// The per-provider contract headers replay asserts are present.
///
/// Presence only — never the value. The recorded allowlist pins the value
/// headers (`content-type`, `accept`); these pin the headers whose values
/// are either credentials (never recorded, by policy) or version strings, so
/// a client refactor that stops sending one fails replay exactly like a
/// body drift instead of passing the whole suite and failing only against
/// the real provider. An unknown provider asserts nothing — the table
/// covers the corpus's wire dialects.
#[must_use]
pub fn contract_headers(provider: &str) -> &'static [&'static str] {
    match provider {
        "anthropic" | "zai" => &["x-api-key", "anthropic-version"],
        "gemini" => &["x-goog-api-key"],
        "openai" | "deepseek" | "grok" | "openai-compat" => &["authorization"],
        _ => &[],
    }
}

/// Why a request replayed against nothing.
///
/// Each miss names what the request lacked, so a drifted client is told which
/// rule it broke rather than being served the wrong response.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Miss {
    /// No recorded interaction shares the request's method and path, or
    /// carries every query pair the request spells.
    NoRoute,
    /// The route matched but the request lacks this contract header.
    ///
    /// The first absent one in the provider's order, by name.
    HeaderMissing(String),
    /// The route and headers matched, but no candidate carries the request's
    /// body bytes; `candidates` is how many interactions looked like the
    /// request up to that point.
    BodyMismatch {
        /// The interactions that shared the route, query, and headers.
        ///
        /// How many looked like the request up to its body, so a reader can tell a
        /// lone drift from a route many recordings share.
        candidates: usize,
    },
    /// A candidate carries a base64 body, which this engine refuses to
    /// replay rather than matching nothing and serving nothing.
    BinaryBody,
}

impl fmt::Display for Miss {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRoute => write!(f, "no recorded interaction matches the request's route"),
            Self::HeaderMissing(name) => {
                write!(f, "the request lacks the contract header {name:?}")
            }
            Self::BodyMismatch { candidates } => write!(
                f,
                "the request body matches none of the {candidates} recorded interaction(s) on its route"
            ),
            Self::BinaryBody => write!(
                f,
                "a recorded interaction on this route carries a binary body, which is not replayed"
            ),
        }
    }
}

impl std::error::Error for Miss {}

/// The method spelled as a cassette records and matches it.
///
/// Upper-case, as the recorder writes it and as the index routes on it.
pub(crate) fn method_name(method: Method) -> &'static str {
    match method {
        Method::Get => "GET",
        Method::Post => "POST",
    }
}

/// One route: the recorded method and path, upper-cased for the method; an
/// absent recorded field routes on anything.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Route {
    method: String,
    path: String,
}

impl Route {
    fn of(method: &str, path: &str) -> Self {
        Self {
            method: method.to_ascii_uppercase(),
            path: path.to_string(),
        }
    }
}

/// A parsed cassette, indexed for replay.
///
/// Built once from a [`CassetteFile`]; [`find`](Self::find) answers each
/// request from the index without touching the file again.
#[derive(Debug)]
pub struct ReplayIndex {
    /// The provider the cassette names, which selects the contract headers.
    ///
    /// Kept from the file for [`provider`](Self::provider) and the header check in
    /// [`find`](Self::find).
    provider: String,
    /// The interactions in file order.
    ///
    /// The first matching interaction wins a replay, as the harness's first
    /// registered mock does.
    interactions: Vec<Interaction>,
    /// Each route to the interactions that share it, in file order.
    ///
    /// A route is the recorded method and path; an absent recorded field routes on
    /// anything, which is why a lookup consults four keys.
    routes: BTreeMap<Route, Vec<usize>>,
}

impl ReplayIndex {
    /// Index `file` for replay, keeping its provider's contract headers.
    ///
    /// The file is consumed; [`interactions`](Self::interactions) hands its
    /// exchanges back by reference.
    #[must_use]
    pub fn new(file: CassetteFile) -> Self {
        let mut routes: BTreeMap<Route, Vec<usize>> = BTreeMap::new();
        for (position, interaction) in file.interactions.iter().enumerate() {
            let route = Route::of(
                interaction.when.method.as_deref().unwrap_or_default(),
                interaction.when.path.as_deref().unwrap_or_default(),
            );
            routes.entry(route).or_default().push(position);
        }
        Self {
            provider: file.provider,
            interactions: file.interactions,
            routes,
        }
    }

    /// The provider the cassette names.
    ///
    /// As read: the directory a fixture lies in, or the value a written file
    /// carries.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// The interactions in file order.
    ///
    /// Read-only, for a caller that reports what a cassette holds.
    #[must_use]
    pub fn interactions(&self) -> &[Interaction] {
        &self.interactions
    }

    /// The positions on the request's route: the recorded method and path,
    /// or a recording that left either open, and every recorded query pair
    /// present in the request with its recorded value.
    fn candidates(&self, method: &str, path: &str, query: &[(String, String)]) -> Vec<usize> {
        let exact = self.routes.get(&Route::of(method, path));
        let any_method = self.routes.get(&Route::of("", path));
        let any_path = self.routes.get(&Route::of(method, ""));
        let anything = self.routes.get(&Route::of("", ""));
        let mut positions: Vec<usize> = exact
            .into_iter()
            .chain(any_method)
            .chain(any_path)
            .chain(anything)
            .flatten()
            .copied()
            .collect();
        positions.sort_unstable();
        positions.dedup();
        positions
            .into_iter()
            .filter(|position| {
                self.interactions
                    .get(*position)
                    .is_some_and(|interaction| recorded_query_covered(&interaction.when, query))
            })
            .collect()
    }

    /// The interaction `request` replays against.
    ///
    /// Method and path route; every recorded query pair must be present with
    /// its value; every recorded header on the allowlist must match by value;
    /// the provider's contract headers must be present; and the body must
    /// match byte for byte. The first interaction in file order that matches
    /// wins, as the harness's first registered mock does.
    ///
    /// # Errors
    ///
    /// [`Miss::NoRoute`] when nothing shares the route; [`Miss::BinaryBody`]
    /// when a candidate carries a base64 body; [`Miss::HeaderMissing`] when
    /// a contract header is absent; [`Miss::BodyMismatch`] when the recorded
    /// headers match but the body does not.
    pub fn find(&self, request: &TransportRequest) -> Result<&Interaction, Miss> {
        let method = method_name(request.method);
        let path = path_of(&request.url);
        let query = query_pairs(&request.url);
        let candidates = self.candidates(method, path, &query);
        if candidates.is_empty() {
            return Err(Miss::NoRoute);
        }
        if candidates.iter().any(|position| {
            self.interactions
                .get(*position)
                .is_some_and(|interaction| interaction.when.body_base64.is_some())
        }) {
            return Err(Miss::BinaryBody);
        }
        for name in contract_headers(&self.provider) {
            if request.header(name).is_none() {
                return Err(Miss::HeaderMissing((*name).to_string()));
            }
        }
        let matched = candidates.iter().find_map(|position| {
            self.interactions.get(*position).filter(|interaction| {
                recorded_headers_match(&interaction.when, request)
                    && recorded_body_matches(interaction, &request.body)
            })
        });
        matched.ok_or(Miss::BodyMismatch {
            candidates: candidates.len(),
        })
    }

    /// The response `interaction` recorded, as one body chunk.
    ///
    /// Status defaults to `200` where the recording left it open, the
    /// allowlisted headers ride as recorded, and a text body is served
    /// verbatim; a base64 body is never reached, since [`find`](Self::find)
    /// refuses the interaction that carries it.
    #[must_use]
    pub fn serve(interaction: &Interaction) -> TransportResponse {
        let headers: Vec<Header> = interaction
            .then
            .header
            .iter()
            .flatten()
            .map(|pair| Header::new(pair.name.clone(), pair.value.clone()))
            .collect();
        let body = interaction
            .then
            .body
            .as_deref()
            .map_or_else(Vec::new, |text| text.as_bytes().to_vec());
        TransportResponse::from_bytes(interaction.then.status.unwrap_or(200), headers, body)
    }
}

/// Whether every recorded query pair is present in `query` with its value.
///
/// A recording without query pairs constrains nothing, and pairs the request
/// sends beyond the recording are ignored — the harness's own rule.
fn recorded_query_covered(when: &WhenSpec, query: &[(String, String)]) -> bool {
    when.query_param.iter().flatten().all(|pair| {
        query
            .iter()
            .any(|(name, value)| *name == pair.name && *value == pair.value)
    })
}

/// Whether every recorded header on the allowlist matches the request by
/// value; a recording without headers constrains nothing.
fn recorded_headers_match(when: &WhenSpec, request: &TransportRequest) -> bool {
    when.header
        .iter()
        .flatten()
        .all(|pair| request.header(&pair.name) == Some(pair.value.as_str()))
}

/// Whether the request body is the recorded body, byte for byte; a
/// recording without a body constrains nothing.
fn recorded_body_matches(interaction: &Interaction, body: &[u8]) -> bool {
    interaction
        .when
        .body
        .as_deref()
        .is_none_or(|recorded| body == recorded.as_bytes())
}
