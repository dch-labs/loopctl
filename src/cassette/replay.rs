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

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;
use std::sync::Mutex;

use crate::error::recover_guard;
use crate::transport::{Header, Method, TransportRequest, TransportResponse};

use super::format::{CassetteFile, Interaction, WhenSpec};
use super::scrub::{CASSETTE_KEY, is_sensitive_query};
use super::scrub::{
    legacy_key_of, legacy_query_pairs, legacy_route, origin_of, path_of, query_pairs,
};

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
    /// value — unless the pair that differs is one the scrub replaced, which
    /// is [`QueryMismatch`](Self::QueryMismatch) instead, since the fix is
    /// different: a host whose credential the scrub replaced has to send the
    /// dummy the cassette holds, not change its route.
    /// The cassette never saw this request, or saw it with different query
    /// bytes.
    NoRoute,
    /// The route matched, but a query pair the request spells differs from
    /// the recording — a pair the scrub replaces by name.
    ///
    /// The recorded value is the replay dummy
    /// ([`CASSETTE_KEY`]), since the
    /// recording never held the real credential; a host replaying with its
    /// real key in that pair misses here, and the message names the pair
    /// without spelling either value, as every miss does. A pair of any
    /// other name that differs stays [`NoRoute`](Self::NoRoute): the
    /// cassette saw a different request.
    QueryMismatch {
        /// The pair's name, as the request spells it.
        ///
        /// The scrub's own name for it is matched case-insensitively and
        /// after one round of percent-decoding, but the host reads the
        /// spelling it sent, so it knows exactly which pair to change.
        name: String,
    },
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
    /// In [`ReplayPolicy::Sequential`], every matching interaction has
    /// already answered one.
    ///
    /// The recording holds no further answer for the request: a retry
    /// beyond what was recorded.
    SequenceExhausted {
        /// How many recorded interactions the request matched.
        ///
        /// All of them have been served already.
        candidates: usize,
    },
}

impl fmt::Display for Miss {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRoute => write!(f, "no recorded interaction matches the request's route"),
            Self::QueryMismatch { name } => write!(
                f,
                "the request's {name:?} query pair differs from the recording, which holds the scrub \
                 dummy; replay clients send the dummy in that pair, not the real credential"
            ),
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
            Self::SequenceExhausted { candidates } => write!(
                f,
                "every one of the {candidates} recorded interaction(s) matching the request has already been served"
            ),
        }
    }
}

impl std::error::Error for Miss {}

/// How [`ReplayIndex::find`] chooses among interactions that match one
/// request.
///
/// The default is [`FirstMatch`](Self::FirstMatch), the stateless rule a
/// cassette has always replayed by. [`Sequential`](Self::Sequential) is
/// opt-in for recordings of a conversation that retried: the *n*th
/// identical request answers from the *n*th matching interaction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReplayPolicy {
    /// The first matching interaction answers every request.
    ///
    /// Stateless: any number of identical requests gets the same recorded
    /// response — the first match — so a cassette replays deterministically
    /// regardless of call count. Matches are ranked before file order — a
    /// byte-identical legacy spelling, then a folded one, then a path-only
    /// or wildcard recording — so a legacy fixture whose first file-order
    /// match was a wildcard answers from a matching absolute recording
    /// later in the file, where the previous engine served the wildcard.
    #[default]
    FirstMatch,
    /// Each matching interaction answers once, in match order.
    ///
    /// A repeated identical request walks the recorded matches in the order
    /// the index ranks them — a byte-identical legacy spelling, then a
    /// folded one, then a path-only portable match, each in file order — so
    /// a recording of a `429` followed by a `200` for the same request
    /// replays that sequence, one answer per call. Once every match has been
    /// served, the next request misses with [`Miss::SequenceExhausted`].
    ///
    /// Identical requests that arrive together each take their own match,
    /// and an answer is taken when its send is first polled: one dropped
    /// before that takes none, and one issued while a sibling held the
    /// last answer finds that answer again once the sibling is dropped
    /// unpolled.
    ///
    /// Taken is final: a send that was polled and then cancelled before
    /// its body was read has still spent its match, and the next identical
    /// request walks on to the following one — or misses with
    /// [`Miss::SequenceExhausted`] when there is none. A client with a
    /// retry layer over a `Sequential` replay therefore consumes one
    /// recorded answer per attempt, read or not, which is the count the
    /// recording made; un-reading an answer cannot put it back.
    Sequential,
}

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

/// What a lookup reads a request as, beside its route.
///
/// Built once per [`ReplayIndex::find`] and handed to
/// [`ReplayIndex::candidates`], so every predicate a candidate is judged by
/// reads the same request the same way. Its fields are the request's
/// readings, never the candidate's, which come from the recording.
#[derive(Clone, Copy)]
struct Lookup<'a> {
    /// The request's method, upper-cased as the route table spells it.
    ///
    /// Folded on both sides, so `post` and `POST` are one route. A recording
    /// that left its method out routes on this one whatever it is.
    method: &'a str,

    /// The path the request routes on.
    ///
    /// [`path_of`](crate::cassette::scrub::path_of)'s reading, which drops
    /// the authority and the query. That is what lets a cassette replay
    /// wherever it is replayed, and what keeps a userinfo out of a route.
    path: &'a str,

    /// The path a legacy recording of this request would be keyed on.
    ///
    /// [`legacy_route`](crate::cassette::scrub::legacy_route)'s reading: the
    /// URL up to its `?`, cleaned on that boundary, as the previous recorder
    /// wrote its keys. Consulted beside `path` for the routes a legacy
    /// recording sits on; equal to `path` for most requests.
    legacy_path: &'a str,

    /// The request's query pairs as this engine reads them.
    ///
    /// The fragment dropped first, since a carrier never sends it. These are
    /// the pairs a path-only recording is held to.
    query: &'a [(String, String)],

    /// The request's query pairs as the previous recorder read them.
    ///
    /// Everything after the first `?`, wherever it sits. These are the pairs
    /// a legacy recording is held to, since that is how it saved them.
    legacy_query: &'a [(String, String)],

    /// The request's legacy key, for a request spelled as an absolute URL.
    ///
    /// [`legacy_key_of`](crate::cassette::scrub::legacy_key_of)'s reading:
    /// the saved URL up to the `?`, scheme and host folded. `None` for a
    /// path-only request, which no legacy recording can match.
    key: Option<&'a str>,

    /// The request's URL up to its `?`, byte for byte as spelled.
    ///
    /// What a legacy recording's saved path is compared with. An exact
    /// spelling is ranked ahead of one that only folds to the same key.
    spelling: &'a str,

    /// The request's origin, for a request that names a host.
    ///
    /// [`origin_of`](crate::cassette::scrub::origin_of)'s reading: scheme
    /// and host, userinfo and default port left out. `None` for a path-only
    /// request, which no origin-bound recording can match.
    origin: Option<&'a str>,
}

/// The route a recorded path is keyed on.
///
/// A recorded path is a routing key, not a URL: it is keyed exactly as the
/// recording saved it, so a stored `//v1/messages` — what the live reader
/// made of `https://host//v1/messages` — stays itself, and the identical
/// request, read the same way, finds it. Only a legacy absolute URL is read
/// as a URL, on the pre-query boundary its own key was written on, to drop
/// its authority and any userinfo in it; the raw-URL readings that strip a
/// scheme-less `//` authority or keep an interior space are for live
/// requests alone.
fn route_key(recorded: &str) -> std::borrow::Cow<'_, str> {
    if legacy_key_of(recorded).is_some() {
        legacy_route(recorded)
    } else {
        std::borrow::Cow::Borrowed(recorded)
    }
}

/// Where a candidate stands against the others on its route.
///
/// Decided in [`ReplayIndex::candidates`] once the query filter has run, and
/// the order [`ReplayIndex::find`] tries candidates in: the first that fully
/// matches answers. A lower rank is therefore a claim that gives way only
/// to a fuller match ahead of it, never to a key that merely matched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Precedence {
    /// A legacy recording whose saved spelling equals the request's byte for
    /// byte.
    ///
    /// The previous engine's literal lookup would have served exactly this
    /// one. So it goes before anything merely folded to the same key, which
    /// that lookup would have refused.
    LegacySpelled,

    /// A legacy recording whose key equals the request's only once folded.
    ///
    /// A match the previous engine would not have made, since the spellings
    /// differed in case. It is offered when no recording spells the request
    /// exactly, because a host spelled in another case still meant this host.
    LegacyFolded,

    /// A path-only or wildcard recording, or one that kept no legacy key.
    ///
    /// Portable: it routes wherever it is replayed. It serves whenever no
    /// legacy candidate ahead of it can answer the request, and never
    /// otherwise loses its place to one.
    Portable,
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

    /// The origins recorded on each path, across every method.
    ///
    /// The index the origin filter reads: two hosts recorded on one path
    /// are two destinations even when each was reached with a different
    /// method, so every bucket on that path — a wildcard's included — asks
    /// a recording's origin to equal the request's. A path recorded against
    /// one host only, or none, asks nothing.
    path_origins: BTreeMap<String, BTreeSet<String>>,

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

    /// How repeated matching requests choose among interactions.
    ///
    /// [`ReplayPolicy::FirstMatch`] unless set by
    /// [`with_policy`](Self::with_policy).
    policy: ReplayPolicy,

    /// Whether every recorded origin must equal the request's, on any path.
    ///
    /// Off by default: a path recorded against one host is portable, so a
    /// cassette replays wherever it is. Set by
    /// [`require_origin_match`](Self::require_origin_match), for a host that
    /// uses replay to catch a wrong destination; a recording that kept no
    /// origin stays eligible either way.
    origin_required: bool,

    /// Positions served in [`ReplayPolicy::Sequential`] mode.
    ///
    /// A set under a mutex: [`find`](Self::find) takes `&self`, and each
    /// match records its position so the next identical request moves on to
    /// the next match. Looking a position up and recording it happen under
    /// one hold of the mutex, so identical requests that arrive together
    /// each take a different match — or miss — and never one match twice.
    /// The replay transport looks a request up on the send's first poll,
    /// never before, so a send nobody polls takes no position at all.
    /// Empty and never read in the default first-match mode.
    served: Mutex<HashSet<usize>>,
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
        let mut path_origins: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut legacy_keys = Vec::with_capacity(file.interactions.len());
        for (position, interaction) in file.interactions.iter().enumerate() {
            let recorded = interaction.when.path.as_deref().unwrap_or_default();
            let routed_path = route_key(recorded);
            if let Some(origin) = interaction.when.origin.as_deref() {
                path_origins
                    .entry(routed_path.to_string())
                    .or_default()
                    .insert(origin.to_string());
            }
            let route = Route::of(
                interaction.when.method.as_deref().unwrap_or_default(),
                &routed_path,
            );
            routes.entry(route).or_default().push(position);
            legacy_keys.push(interaction.when.path.as_deref().and_then(legacy_key_of));
        }
        Self {
            provider: file.provider,
            interactions: file.interactions,
            routes,
            path_origins,
            legacy_keys,
            policy: ReplayPolicy::FirstMatch,
            origin_required: false,
            served: Mutex::new(HashSet::new()),
        }
    }

    /// Choose how repeated matching requests pick among interactions.
    ///
    /// Builder-style; the default is [`ReplayPolicy::FirstMatch`].
    /// [`ReplayPolicy::Sequential`] makes each matching interaction answer
    /// one request, in order, so a recorded retry sequence replays as it
    /// happened; the served count lives in the index, so one index — or one
    /// [`ReplayTransport`](crate::cassette::ReplayTransport) — carries its
    /// place across requests.
    #[must_use]
    pub fn with_policy(mut self, policy: ReplayPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Hold every recorded origin to the request's, on any path.
    ///
    /// Builder-style; off by default, so a single-host route replays
    /// wherever the cassette is and a host that wants replay to catch a
    /// wrong destination asserts it separately. On, a request whose origin
    /// differs from a recording's is no route for it — on a path recorded
    /// against one host as much as on one recorded against several — while a
    /// recording that kept no origin still matches anywhere.
    #[must_use]
    pub fn require_origin_match(mut self) -> Self {
        self.origin_required = true;
        self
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
    /// byte as it was.
    ///
    /// Precedence is decided when a candidate is known to answer, never when
    /// its key matches. Every candidate that passes the query filter is kept
    /// and ranked: a legacy-key match first, and among those a recording
    /// whose saved spelling equals the request's byte for byte ahead of one
    /// that only folds to it, so two recordings that differed in case keep
    /// their own answers; then the path-only and wildcard recordings in file
    /// order. [`find`](Self::find) takes the first that fully matches, so an
    /// exact legacy recording wins when it can answer and a path-only or
    /// wildcard recording serves when it cannot — a legacy recording whose
    /// query or body fails suppresses nothing.
    ///
    /// A path that holds recordings of more than one origin — a capture
    /// that spoke to two hosts on one path, whatever the method each was
    /// reached with — requires a recording's origin to equal the request's,
    /// so each host is served its own response; a recording that kept no
    /// origin stays eligible. The path is judged, not the method-and-path
    /// bucket: two hosts recorded on one path under different methods are
    /// two destinations, and a request to one is not answered from the
    /// other's recording. A wildcard recording is judged on its own key as
    /// well — the empty path it is recorded under, where two hosts are two
    /// destinations on every path — and on the requested path, so having no
    /// path of its own does not slip it past that path's check. A path
    /// recorded against one host only stays portable, whatever another path
    /// or a wildcard recorded — unless the host asked for
    /// [`require_origin_match`](Self::require_origin_match), which binds
    /// every bucket, a single host's included.
    ///
    /// Deduplicated, since the lookups can hand back one position twice. The
    /// wildcard lookups run once, on the live path; the legacy lookups add the
    /// routes a legacy recording of this request sits on when they differ
    /// from the live ones — and bring only legacy recordings, since a
    /// portable recording whose path equals the legacy reading is another
    /// route, not a fallback for this request. Only the query filter
    /// narrows the list; headers and body are judged per candidate in
    /// [`find`](Self::find). Returns the positions and, beside them, the
    /// name of the first sensitive-named query pair a dropped candidate
    /// holds as the dummy while the request spells something else, for
    /// [`find_under`](Self::find_under) to name when nothing is left.
    /// The candidates for `request`, with the first scrubbed pair a dropped
    /// candidate spelled differently.
    ///
    /// Every candidate the query filter removes for a sensitive-named pair
    /// whose recorded value is the dummy is a host sending its real
    /// credential where the cassette holds [`CASSETTE_KEY`]; the first such
    /// pair is handed back so [`find_under`](Self::find_under) can name it
    /// rather than the route, and the convention reaches the host that
    /// never saw the fixture header.
    fn candidates(
        &self,
        request: &Lookup<'_>,
        origin_required: bool,
    ) -> (Vec<usize>, Option<String>) {
        let mut scrubbed_mismatch: Option<String> = None;
        let Lookup {
            method,
            path,
            legacy_path,
            query,
            legacy_query,
            key: request_key,
            spelling: request_spelling,
            origin: request_origin,
        } = *request;
        let mut routed: Vec<(usize, bool)> = Vec::new();
        let origin_bound = origin_required || self.holds_several_origins(path);
        let wildcard_bound = origin_required || self.holds_several_origins("") || origin_bound;
        for (bucket, origin_bound) in [
            (self.routes.get(&Route::of(method, path)), origin_bound),
            (self.routes.get(&Route::of("", path)), origin_bound),
            (self.routes.get(&Route::of(method, "")), wildcard_bound),
            (self.routes.get(&Route::of("", "")), wildcard_bound),
        ] {
            let Some(bucket) = bucket else {
                continue;
            };
            routed.extend(bucket.iter().map(|position| (*position, origin_bound)));
        }
        if legacy_path != path {
            let origin_bound = origin_required || self.holds_several_origins(legacy_path);
            for bucket in [
                self.routes.get(&Route::of(method, legacy_path)),
                self.routes.get(&Route::of("", legacy_path)),
            ]
            .into_iter()
            .flatten()
            {
                routed.extend(
                    bucket
                        .iter()
                        .filter(|position| {
                            self.legacy_keys
                                .get(**position)
                                .is_some_and(Option::is_some)
                        })
                        .map(|position| (*position, origin_bound)),
                );
            }
        }
        routed.sort_unstable();
        let mut merged: Vec<(usize, bool)> = Vec::with_capacity(routed.len());
        for (position, origin_bound) in routed {
            match merged.last_mut() {
                Some((last, bound)) if *last == position => *bound |= origin_bound,
                _ => merged.push((position, origin_bound)),
            }
        }
        let mut ranked: Vec<(Precedence, usize)> = Vec::with_capacity(merged.len());
        for (position, origin_bound) in merged {
            let Some(interaction) = self.interactions.get(position) else {
                continue;
            };
            if origin_bound
                && interaction
                    .when
                    .origin
                    .as_deref()
                    .is_some_and(|recorded| Some(recorded) != request_origin)
            {
                continue;
            }
            let legacy = match self.legacy_keys.get(position).and_then(Option::as_deref) {
                Some(recorded) => match request_key {
                    Some(request) if recorded == request => true,
                    _ => continue,
                },
                None => false,
            };
            if !recorded_query_covered(&interaction.when, if legacy { legacy_query } else { query })
            {
                if scrubbed_mismatch.is_none()
                    && let Some(name) = first_scrubbed_mismatch(
                        &interaction.when,
                        if legacy { legacy_query } else { query },
                    )
                {
                    scrubbed_mismatch = Some(name);
                }
                continue;
            }
            let precedence = if !legacy {
                Precedence::Portable
            } else if interaction.when.path.as_deref() == Some(request_spelling) {
                Precedence::LegacySpelled
            } else {
                Precedence::LegacyFolded
            };
            ranked.push((precedence, position));
        }
        ranked.sort_unstable();
        (
            ranked.into_iter().map(|(_, position)| position).collect(),
            scrubbed_mismatch,
        )
    }

    /// Whether `path` holds recordings of more than one origin.
    ///
    /// Read off the per-path index built with the routes, across every
    /// method the path was recorded with: origins are told apart where more
    /// than one was recorded on the requested path, so two hosts reached on
    /// one path by different methods are two destinations, while a path
    /// recorded against one host only stays portable whatever another path
    /// recorded.
    fn holds_several_origins(&self, path: &str) -> bool {
        self.path_origins
            .get(path)
            .is_some_and(|origins| origins.len() > 1)
    }

    /// The interaction `request` replays against.
    ///
    /// Method and path route; every recorded query pair must be present with
    /// its value; every recorded header on the allowlist must match by value;
    /// the provider's contract headers must be present; and the body must
    /// match byte for byte. Candidates are tried in the order
    /// the candidate ranking gives them and the first that matches
    /// wins: a legacy recording spelled as the request, then one folded to
    /// it, then a path-only or wildcard recording — so a portable exchange
    /// serves exactly when no legacy one can. A candidate carrying a base64
    /// body on either side is skipped
    /// rather than matched, so a text exchange on the same route still
    /// replays; it is named only when the whole route was binary.
    ///
    /// # Errors
    ///
    /// [`Miss::NoRoute`] when nothing shares the route;
    /// [`Miss::QueryMismatch`] when a route shared everything but a
    /// sensitive-named query pair the recording holds as the scrub dummy —
    /// the host sent its real credential; [`Miss::BinaryBody`]
    /// when every candidate on the route carries a base64 body;
    /// [`Miss::HeaderMissing`] when a contract header is absent;
    /// [`Miss::HeaderMismatch`] when a recorded allowlist header differs;
    /// [`Miss::BodyMismatch`] when the recorded headers match but the body
    /// does not; [`Miss::SequenceExhausted`] in
    /// [`ReplayPolicy::Sequential`] when every matching interaction has
    /// already been served.
    pub fn find(&self, request: &TransportRequest) -> Result<&Interaction, Miss> {
        self.find_under(request, self.policy, self.origin_required)
    }

    /// [`find`](Self::find) under `policy` rather than the index's own.
    ///
    /// For the replay transport, whose policy lives on the transport and
    /// whose lookup happens on a send's first poll; the answer and the
    /// errors are the same.
    ///
    /// # Errors
    ///
    /// As [`find`](Self::find).
    pub(crate) fn find_under(
        &self,
        request: &TransportRequest,
        policy: ReplayPolicy,
        origin_required: bool,
    ) -> Result<&Interaction, Miss> {
        let method = method_name(request.method);
        let path = path_of(&request.url);
        let query = query_pairs(&request.url);
        let legacy = legacy_query_pairs(&request.url);
        let legacy_path = legacy_route(&request.url);
        let (candidates, scrubbed_mismatch) = self.candidates(
            &Lookup {
                method,
                path: &path,
                legacy_path: &legacy_path,
                query: &query,
                legacy_query: &legacy,
                key: legacy_key_of(&request.url).as_deref(),
                spelling: request.url.split('?').next().unwrap_or(&request.url),
                origin: origin_of(&request.url).as_deref(),
            },
            origin_required,
        );
        if candidates.is_empty() {
            return match scrubbed_mismatch {
                Some(name) => Err(Miss::QueryMismatch { name }),
                None => Err(Miss::NoRoute),
            };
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
        let mut served_matches = 0_usize;
        for position in &candidates {
            let Some(interaction) = self.interactions.get(*position) else {
                continue;
            };
            if interaction.when.body_base64.is_some() || interaction.then.body_base64.is_some() {
                binary_skipped = binary_skipped.saturating_add(1);
                continue;
            }
            considered = considered.saturating_add(1);
            let matching_header = first_header_mismatch(&interaction.when, request);
            let matches =
                matching_header.is_none() && recorded_body_matches(interaction, &request.body);
            if matches && policy == ReplayPolicy::Sequential {
                let mut served = recover_guard(self.served.lock());
                if served.contains(position) {
                    served_matches = served_matches.saturating_add(1);
                    continue;
                }
                served.insert(*position);
                return Ok(interaction);
            }
            match matching_header {
                Some(name) => header_missed = header_missed.or(Some(name)),
                None if matches => return Ok(interaction),
                None => body_blocked = body_blocked.saturating_add(1),
            }
        }
        if served_matches > 0 {
            return Err(Miss::SequenceExhausted {
                candidates: served_matches,
            });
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

/// The first sensitive-named query pair on which `when` and `query` differ
/// while the recording holds the replay dummy, by the request's spelling.
///
/// The signature of a host sending its real credential where the cassette
/// holds [`CASSETTE_KEY`]: the pair's name is one the scrub replaces, the
/// recorded value is the dummy, and the request spells something else. A
/// recording that holds a value other than the dummy, or a pair of a name
/// the scrub never touches, answers `None` — that is a different request,
/// not a credential in the wrong spelling.
fn first_scrubbed_mismatch(when: &WhenSpec, query: &[(String, String)]) -> Option<String> {
    when.query_param.iter().flatten().find_map(|pair| {
        let sensitive = is_sensitive_query(&pair.name);
        let dummy = pair.value == CASSETTE_KEY;
        let differs = !query
            .iter()
            .any(|(name, value)| *name == pair.name && *value == pair.value);
        (sensitive && dummy && differs).then(|| pair.name.clone())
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
