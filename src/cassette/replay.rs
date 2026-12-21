//! Replay: the interaction a request replays against, found by bytes, and
//! the response it serves.
//!
//! [`ReplayIndex`] holds a parsed cassette and answers one question —
//! which recorded exchange does this [`TransportRequest`] replay against?
//! — by the cassette's matching rules, in memory: the method and path route,
//! every recorded query pair must be present with its recorded value (order
//! and extra pairs aside), every recorded header on the allowlist must match
//! by value, the provider's contract headers must be present (never their
//! values — credentials are never recorded), and the body must match byte
//! for byte. A miss names itself through [`Miss`], so a drifted request is
//! refused by name rather than served the wrong response.
//!
//! One recorded header reads looser than it spells: an `accept` of `*/*` is
//! satisfied by a request that sends no `accept` at all, as HTTP defines
//! it — a carrier that injects the wildcard for every request recorded it,
//! and a carrier that injects nothing is not drift.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::transport::{Header, Method, TransportRequest, TransportResponse};

use super::format::{CassetteFile, Interaction, WhenSpec};
use super::scrub::{legacy_key_of, legacy_query_pairs, origin_of, path_of, query_pairs};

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
/// A transport spells it into the exchange's configuration error; the index's
/// caller matches on it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Miss {
    /// No recorded interaction shares the request's method and path.
    ///
    /// Or none carries every query pair the request spells with its recorded
    /// value.
    /// The cassette never saw this request, or saw it with different query
    /// bytes.
    NoRoute,
    /// The route matched but the request lacks this contract header.
    ///
    /// The first absent one in the provider's order, by name.
    /// Only presence is checked; the value is the credential's business.
    HeaderMissing(String),
    /// The route and recorded headers matched, but no candidate carries the
    /// request's body bytes.
    ///
    /// `candidates` is how many interactions had the request's headers and
    /// differed only in the body, so a reader can tell a lone drift from a
    /// route many recordings share. An interaction whose recorded headers
    /// differ is reported as a header miss instead, since that is the rule
    /// it broke.
    BodyMismatch {
        /// The interactions that shared the route, query, and headers.
        ///
        /// How many interactions had the request's headers and differed only
        /// in the body, so a reader can tell a lone drift from a route many
        /// recordings share. An interaction whose recorded headers differ is
        /// not counted: it never got as far as its body.
        candidates: usize,
    },
    /// A recorded header on the allowlist differs from the request's, and no
    /// candidate on the route matched the request's headers.
    ///
    /// The first recorded header that differs, by name. Only the recorded
    /// allowlist is compared by value — contract headers are judged by
    /// presence ([`HeaderMissing`](Self::HeaderMissing)) — so a name here is
    /// one the recording kept, `content-type` or `accept`.
    HeaderMismatch {
        /// The recorded header whose value the request spelled differently.
        ///
        /// The first such header of the first candidate on the route, in the
        /// recording's own spelling. One name is reported even when several
        /// candidates and several headers differ: the first is the one to fix.
        name: String,
    },
    /// A candidate carries a base64 body, which this engine refuses to replay
    /// — and it was the whole route.
    ///
    /// A candidate that carries one is skipped, so a text exchange recorded
    /// on the same route still replays past it; the miss is named only when
    /// every candidate on the route carried one and nothing could be served.
    /// Matching nothing and serving nothing would lose the drift guard
    /// silently, so the index refuses the fixture by name.
    /// A cassette never gains a binary body through this engine, since the
    /// recorder refuses one on the way in.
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
            Self::HeaderMismatch { name } => {
                write!(
                    f,
                    "the request's {name:?} header differs from the recording"
                )
            }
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
/// The seam's enum has two spellings and no `Display`, so the table lives here
/// once.
pub(crate) fn method_name(method: Method) -> &'static str {
    match method {
        Method::Get => "GET",
        Method::Post => "POST",
    }
}

/// One route: the recorded method and path, upper-cased for the method.
///
/// An absent recorded field routes on anything, which is why a lookup
/// consults four keys: the exact pair, either wildcard, and both. The method
/// is folded to upper-case on both sides, so `post` and `POST` are one route.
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
/// Routes are grouped so a request compares only against the interactions that
/// could match it.
#[derive(Debug)]
pub struct ReplayIndex {
    /// The provider the cassette names, which selects the contract headers.
    ///
    /// Kept from the file for [`provider`](Self::provider) and the header check
    /// in [`find`](Self::find).
    /// An unknown provider asserts nothing beyond the recorded bytes.
    provider: String,
    /// The interactions in file order.
    ///
    /// The first matching interaction in file order wins a replay.
    /// Positions in the route table index into this vector.
    interactions: Vec<Interaction>,
    /// Each route to the interactions that share it, in file order.
    ///
    /// A route is the recorded method and path; an absent recorded field routes
    /// on anything, which is why a lookup consults four keys.
    /// Positions are in file order within each route, so the file's own order
    /// decides a replay.
    routes: BTreeMap<Route, Vec<usize>>,

    /// Each interaction's legacy key, for a recording spelled as an
    /// absolute URL.
    ///
    /// `None` for a path-only recording, which routes wherever it is
    /// replayed. `Some` is the URL the previous recorder saved, up to its
    /// `?`, with scheme and host folded and every other byte as it was — the
    /// string that recorder's lookup compared, so two hosts, two passwords,
    /// two path spellings, or two fragments it told apart stay two routes, and
    /// its query is read the way that recorder read it.
    legacy_keys: Vec<Option<String>>,
}

impl ReplayIndex {
    /// Index `file` for replay, keeping its provider's contract headers.
    ///
    /// The file is consumed; [`interactions`](Self::interactions) hands its
    /// exchanges back by reference.
    /// Building the index never reads the disk — the file was already parsed.
    /// A recorded path is indexed by what it routes on: a path spelled as an
    /// absolute URL — the previous recorder's spelling, which a version-1
    /// cassette made with it still carries — is keyed by its path alone, so
    /// such a cassette replays the requests it did when it was made, while a
    /// path-only key and an absent path, the wildcard, are indexed as they
    /// are.
    /// Such a recording is also remembered by its legacy key, and keeps the
    /// things that recorder's lookup compared: a request must come from its
    /// scheme and authority with the same userinfo and the same pre-query
    /// fragment, so two hosts — or two fragments — on one path stay two
    /// routes, and its query is read from the request the way that recorder
    /// read it.
    #[must_use]
    pub fn new(file: CassetteFile) -> Self {
        let mut routes: BTreeMap<Route, Vec<usize>> = BTreeMap::new();
        let mut legacy_keys = Vec::with_capacity(file.interactions.len());
        for (position, interaction) in file.interactions.iter().enumerate() {
            let recorded = interaction.when.path.as_deref().unwrap_or_default();
            let route = Route::of(
                interaction.when.method.as_deref().unwrap_or_default(),
                &path_of(recorded),
            );
            routes.entry(route).or_default().push(position);
            legacy_keys.push(interaction.when.path.as_deref().and_then(legacy_key_of));
        }
        Self {
            provider: file.provider,
            interactions: file.interactions,
            routes,
            legacy_keys,
        }
    }

    /// The provider the cassette names.
    ///
    /// As read: the directory a fixture lies in, or the value a written file
    /// carries.
    /// It is reported with a miss, so a host can tell which cassette a drifted
    /// request was held to.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// The interactions in file order.
    ///
    /// Read-only, for a caller that reports what a cassette holds.
    /// A hit from [`find`](Self::find) is one of these.
    #[must_use]
    pub fn interactions(&self) -> &[Interaction] {
        &self.interactions
    }

    /// The positions on the request's route: the recorded method and path, or a
    /// recording that left either open, and every recorded query pair present
    /// in the request with its recorded value.
    /// A recording the previous recorder made — its path an absolute URL —
    /// is held to what that recorder's lookup compared: the request's pairs
    /// read the way it read them, so the pairs it saved keep constraining
    /// the requests it matches, and the request's legacy key equal to its
    /// own — the saved URL up to the `?`, scheme and host folded, every other
    /// byte as it was. A path-only recording routes wherever it is replayed,
    /// and yields to an exact legacy match: a request spelled as an absolute
    /// URL is served by the recording made for that URL when there is one, as
    /// the base's literal lookup served it, and by a path-only recording only
    /// when there is not. That precedence is a path-only recording's alone: a
    /// recording with no path, or an empty one, is the wildcard, keyed
    /// separately by the base and never dropped for an exact match, so it
    /// still serves a request the exact legacy recording cannot.
    ///
    /// A route that holds recordings of more than one origin — a capture that
    /// spoke to two hosts on one path — requires a recording's origin to
    /// equal the request's, so each host is served its own response; a
    /// recording that kept no origin stays eligible. A route with one origin,
    /// or none, asks nothing, so a single-host cassette still replays
    /// wherever it is replayed.
    ///
    /// Returned in file order, so the first match is the file's first, and
    /// deduplicated, since the four lookups can hand back one position twice.
    /// Only the query filter narrows them here; headers and body are judged
    /// per candidate in [`find`](Self::find).
    fn candidates(
        &self,
        method: &str,
        path: &str,
        query: &[(String, String)],
        legacy_query: &[(String, String)],
        request_key: Option<&str>,
        request_origin: Option<&str>,
    ) -> Vec<usize> {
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
        let origins: BTreeSet<&str> = positions
            .iter()
            .filter_map(|position| self.interactions.get(*position))
            .filter_map(|interaction| interaction.when.origin.as_deref())
            .collect();
        let several_origins = origins.len() > 1;
        let exact = request_key.is_some()
            && positions.iter().any(|position| {
                self.legacy_keys.get(*position).and_then(Option::as_deref) == request_key
            });
        positions
            .into_iter()
            .filter(|position| {
                self.interactions.get(*position).is_some_and(|interaction| {
                    let path_only = interaction
                        .when
                        .path
                        .as_deref()
                        .is_some_and(|path| !path.is_empty());
                    if several_origins
                        && interaction
                            .when
                            .origin
                            .as_deref()
                            .is_some_and(|recorded| Some(recorded) != request_origin)
                    {
                        return false;
                    }
                    let legacy = match self.legacy_keys.get(*position).and_then(Option::as_deref) {
                        Some(recorded) => match request_key {
                            Some(request) if recorded == request => true,
                            _ => return false,
                        },
                        None if exact && path_only => return false,
                        None => false,
                    };
                    recorded_query_covered(
                        &interaction.when,
                        if legacy { legacy_query } else { query },
                    )
                })
            })
            .collect()
    }

    /// The interaction `request` replays against.
    ///
    /// Method and path route; every recorded query pair must be present with
    /// its value; every recorded header on the allowlist must match by value;
    /// the provider's contract headers must be present; and the body must
    /// match byte for byte. The first interaction in file order that matches
    /// wins. A candidate carrying a base64 body on either side is skipped
    /// rather than matched, so a text exchange on the same route still
    /// replays; it is named only when the whole route was binary.
    ///
    /// # Errors
    ///
    /// [`Miss::NoRoute`] when nothing shares the route; [`Miss::BinaryBody`]
    /// when every candidate on the route carries a base64 body;
    /// [`Miss::HeaderMissing`] when a contract header is absent;
    /// [`Miss::HeaderMismatch`] when a recorded allowlist header differs;
    /// [`Miss::BodyMismatch`] when the recorded headers match but the body
    /// does not.
    pub fn find(&self, request: &TransportRequest) -> Result<&Interaction, Miss> {
        let method = method_name(request.method);
        let path = path_of(&request.url);
        let query = query_pairs(&request.url);
        let legacy = legacy_query_pairs(&request.url);
        let legacy_key = legacy_key_of(&request.url);
        let origin = origin_of(&request.url);
        let candidates = self.candidates(
            method,
            &path,
            &query,
            &legacy,
            legacy_key.as_deref(),
            origin.as_deref(),
        );
        if candidates.is_empty() {
            return Err(Miss::NoRoute);
        }
        for name in contract_headers(&self.provider) {
            if request.header(name).is_none() {
                return Err(Miss::HeaderMissing((*name).to_string()));
            }
        }
        let mut body_blocked = 0_usize;
        let mut header_missed: Option<String> = None;
        let mut binary_skipped = 0_usize;
        let mut considered = 0_usize;
        for position in &candidates {
            let Some(interaction) = self.interactions.get(*position) else {
                continue;
            };
            if interaction.when.body_base64.is_some() || interaction.then.body_base64.is_some() {
                binary_skipped = binary_skipped.saturating_add(1);
                continue;
            }
            considered = considered.saturating_add(1);
            match first_header_mismatch(&interaction.when, request) {
                Some(name) => header_missed = header_missed.or(Some(name)),
                None if recorded_body_matches(interaction, &request.body) => {
                    return Ok(interaction);
                }
                None => body_blocked = body_blocked.saturating_add(1),
            }
        }
        if body_blocked > 0 {
            return Err(Miss::BodyMismatch {
                candidates: body_blocked,
            });
        }
        if considered == 0 && binary_skipped > 0 {
            return Err(Miss::BinaryBody);
        }
        Err(Miss::HeaderMismatch {
            name: header_missed.unwrap_or_default(),
        })
    }

    /// The response `interaction` recorded, as one body chunk.
    ///
    /// Status defaults to `200` where the recording left it open, the
    /// allowlisted headers ride as recorded, and a text body is served
    /// verbatim; a base64 body is never reached, since [`find`](Self::find)
    /// skips the interaction that carries it.
    /// Everything the client sees is what the scrub let into the file — nothing
    /// is reconstructed or reclassified.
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
/// sends beyond the recording are ignored — the rule every replay here keeps.
/// Order is never compared, so a reordered query still hits.
fn recorded_query_covered(when: &WhenSpec, query: &[(String, String)]) -> bool {
    when.query_param.iter().flatten().all(|pair| {
        query
            .iter()
            .any(|(name, value)| *name == pair.name && *value == pair.value)
    })
}

/// The first recorded header on the allowlist the request spells differently,
/// by name, or `None` when every one of them matches.
///
/// A recording without headers constrains nothing.
/// A recorded `accept: */*` also matches a request without an `accept` header:
/// the wildcard is what an absent `accept` means, so a carrier that injects
/// `*/*` on every request — as the reqwest carrier does — records a header a
/// carrier that injects nothing is not drifting from.
/// Any other recorded header must match by value; a mismatch is its own miss,
/// [`Miss::HeaderMismatch`], since a reader told to look at the body would
/// look in the wrong place.
fn first_header_mismatch(when: &WhenSpec, request: &TransportRequest) -> Option<String> {
    when.header.iter().flatten().find_map(|pair| {
        let sent = request.header(&pair.name);
        let matches = sent == Some(pair.value.as_str())
            || (pair.name.eq_ignore_ascii_case("accept") && pair.value == "*/*" && sent.is_none());
        (!matches).then(|| pair.name.clone())
    })
}

/// Whether the request body is the recorded body, byte for byte.
///
/// A recording without a body constrains nothing.
/// Bytes are compared as sent, with no normalisation, so whitespace is drift
/// too.
fn recorded_body_matches(interaction: &Interaction, body: &[u8]) -> bool {
    interaction
        .when
        .body
        .as_deref()
        .is_none_or(|recorded| body == recorded.as_bytes())
}
