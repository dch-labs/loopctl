//! The scrub policy: what a cassette keeps, and what it must never hold.
//!
//! Redact real data, never invent data. Credentials never enter a file —
//! a request header that carries one is dropped, by its name or by the
//! host's own [`sensitive`](Header::sensitive) mark, never recorded under a
//! placeholder name, and a sensitive query value becomes
//! [`CASSETTE_KEY`], the dummy replay clients are configured with, so the
//! scrubbed bytes are the bytes replay sends. Response headers are kept to
//! an allowlist and never carry a sensitive mark's value either, since
//! everything else a provider sends is noise at best and a leak at worst.
//! Provider-generated ids become deterministic placeholders across the whole
//! file, so a re-recorded cassette answers the same interactions without a
//! hand-edit pass. [`scan_for_secrets`] then reads a finished file for
//! anything that must never be committed, and the
//! recorder refuses to write a file it flags.
//!
//! Two layers share one policy: [`scrub`] runs over recorded
//! [`Interaction`]s before a file is written, and the `keep_*` functions
//! read a live [`TransportRequest`](crate::transport::TransportRequest) or
//! [`TransportResponse`] the way a recording would — without touching it,
//! since a recording transport forwards the exchange as it came.

use std::borrow::Cow;

use crate::transport::{Header, TransportResponse};

use super::format::{Interaction, Pair};

/// The api-key value replay builds clients with.
///
/// Sensitive query parameters are scrubbed to this exact string, so a
/// replay client configured with it produces the recorded request bytes.
/// Request headers are never recorded or matched, so header auth accepts
/// any dummy value.
pub const CASSETTE_KEY: &str = "cassette-key";

/// Request header names that must never appear in a cassette.
///
/// These carry credentials verbatim, so a recording never keeps them and the
/// scrubber removes any that slip through — the safety scan then flags the file
/// if one somehow survived both.
/// The AWS signature headers (`x-amz-*`) are dropped by the same rule, since
/// they carry session credentials.
pub const FORBIDDEN_HEADERS: [&str; 4] = ["authorization", "x-api-key", "api-key", "cookie"];

/// Request header names a cassette keeps and replay matches by value.
///
/// The recording rule captured exactly these; everything else a client sends is
/// ignored on replay, and anything recorded here that a client builds
/// differently misses.
/// The list is deliberately two names long: each is load-bearing for the wire,
/// and every other header is a credential or noise.
pub const REQUEST_HEADER_ALLOWLIST: [&str; 2] = ["content-type", "accept"];

/// Response headers preserved in a cassette.
///
/// `content-type` is load-bearing for replay (the SSE parser keys off it)
/// and `retry-after` feeds the retry machinery — 429 cassettes must carry
/// it. Every other response header is noise at best and a leak at worst, so
/// the scrubber drops it.
pub const RESPONSE_HEADER_ALLOWLIST: [&str; 2] = ["content-type", "retry-after"];

/// Query parameter names whose values are scrubbed to [`CASSETTE_KEY`].
///
/// Gemini-style APIs put the credential in the query string, so unlike headers
/// these are recorded (replay matches them) — the value is rewritten to the
/// fixed dummy, which replay clients also use.
/// A client configured with [`CASSETTE_KEY`] sends the recorded bytes, which
/// is what makes a query credential matchable at all.
/// The names are the wire tap's, so a credential is the same set of names to
/// the scrubber, the miss message, and the tap. A name is matched after one
/// round of percent-decoding, with tab, line feed, and carriage return
/// ignored as a URL parser ignores them; one escaped more than once is not
/// matched, and its value is kept for a person to review.
pub const SENSITIVE_QUERY_PARAMS: [&str; 6] =
    ["key", "api_key", "apikey", "token", "access_token", "sig"];

/// Prefixes of provider-generated ids replaced with deterministic
/// placeholders during recording.
///
/// Message, call, and completion ids differ between two recordings of the same
/// exchange, so replay matching would drift on every re-take; substituting a
/// stable placeholder per prefix keeps a re-recorded cassette answering the
/// same interactions without a hand-edit pass.
/// Discovery and replacement share one token grammar (`is_id_byte`), so an
/// id-shaped suffix inside a longer client word is never touched.
pub const GENERATED_ID_PREFIXES: [&str; 5] = ["msg_", "call_", "cmpl-", "chatcmpl-", "resp_"];

/// The request-header names a recording must drop.
///
/// Every AWS signature header is dropped with the forbidden set, since it
/// carries session credentials.
/// Names are compared without regard to case, as a client may spell them either
/// way.
fn is_forbidden_header(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    FORBIDDEN_HEADERS.contains(&name.as_str()) || name.starts_with("x-amz-")
}

/// Whether a query parameter's value is a credential.
///
/// By name, against [`SENSITIVE_QUERY_PARAMS`], case-insensitively, with the
/// name read as the carrier's URL parser reads it: tab, line feed, and
/// carriage return ignored, since a parser strips them from a URL before it
/// is sent and `access_\ttoken` reaches the provider as `access_token`; and
/// the name's percent-escapes decoded once for the comparison, since a client
/// may spell `access%5Ftoken` or `%61pi_key` and the wire treats it as the
/// same name.
/// The bytes are removed before the decoding as well, since the parser removes
/// them before it decodes: `%6\t1pi_key` is `api_key` to the provider.
/// A name escaped more than once (`%2561pi_key`) is not recognised — the
/// scrubber decodes once, as a URL parser does — and its value is kept, which
/// is one of the reasons a cassette's query values are reviewed before it is
/// shared. A match's value becomes [`CASSETTE_KEY`] on the way into a
/// cassette, while the recorded pair keeps the name as it was spelled.
pub(crate) fn is_sensitive_query(name: &str) -> bool {
    let spelled = without_ignored_bytes(name);
    spells_sensitive_name(&spelled)
        || percent_decoded(&spelled).is_some_and(|decoded| spells_sensitive_name(&decoded))
}

/// `name` with the bytes a URL parser removes from a URL before it reads
/// anything: tab, line feed, and carriage return.
///
/// Removed ahead of both comparisons, raw and decoded, because the parser
/// removes them ahead of both: `%6\t1pi_key` is `%61pi_key` on the wire and
/// `api_key` once decoded. Only the comparison sees this spelling — the
/// recorded pair keeps the name as the client sent it.
fn without_ignored_bytes(name: &str) -> String {
    name.chars()
        .filter(|c| !matches!(c, '\t' | '\n' | '\r'))
        .collect()
}

/// Whether `name` is one of [`SENSITIVE_QUERY_PARAMS`], case-insensitively
/// and with tab, line feed, and carriage return ignored.
///
/// Read the same way on the decoded name, so an escape that decodes to one
/// of those bytes (`%09`) is treated conservatively. A value under such a
/// name is scrubbed, never kept on the ground that a provider would see the
/// byte.
fn spells_sensitive_name(name: &str) -> bool {
    let spelled: String = name
        .chars()
        .filter(|c| !matches!(c, '\t' | '\n' | '\r'))
        .map(|c| c.to_ascii_lowercase())
        .collect();
    SENSITIVE_QUERY_PARAMS.contains(&spelled.as_str())
}

/// `name` with its percent-escapes decoded, for comparison against the
/// sensitive names alone.
///
/// An escape that is not two hex digits, or decoded bytes that are not UTF-8,
/// answer `None`, and the caller compares the name as spelled: a name the
/// client could not have meant as an escape is not one. The decoded text is
/// never recorded or matched — only the sensitive-name comparison sees it.
fn percent_decoded(name: &str) -> Option<String> {
    let mut out = Vec::with_capacity(name.len());
    let mut bytes = name.as_bytes().iter().copied();
    while let Some(byte) = bytes.next() {
        if byte == b'%' {
            let high = bytes.next().and_then(|b| char::from(b).to_digit(16))?;
            let low = bytes.next().and_then(|b| char::from(b).to_digit(16))?;
            let value = high.checked_mul(16)?.checked_add(low)?;
            out.push(u8::try_from(value).ok()?);
        } else {
            out.push(byte);
        }
    }
    String::from_utf8(out).ok()
}

/// One header as the pair a cassette keeps.
///
/// Name and value as sent; a header's sensitive mark never enters a file,
/// because a header that carries one never reaches this function — both keep
/// passes drop it whole, mark and value.
/// The pair is what the cassette's YAML spells as a `{name, value}` map.
fn pair_of(header: &Header) -> Pair {
    Pair {
        name: header.name.clone(),
        value: header.value.clone(),
    }
}

/// The path a URL routes on: what follows the authority, before the `?`.
///
/// A cassette records and matches the path alone — the host is where the
/// recording was made, never where it replays — so a request to another host
/// for the same path hits. The query is matched pair by pair instead, so a
/// reordered query still hits; a URL spelled without a scheme is taken to be
/// a path already, and a URL whose authority ends the string routes on `/`.
/// Every slash between the scheme and the authority is skipped, as a URL
/// parser skips them, and the authority ends at the first slash after it —
/// so `https:////user:pw@host/v1`, which a parser reads as a request to
/// `host` carrying the userinfo `user:pw`, routes on `/v1`, and the userinfo
/// never reaches a recorded path or a miss message.
/// For the schemes a parser reads with backslashes as slashes (`http`,
/// `https`, `ws`, `wss`, `ftp`) a backslash is a separator and becomes the
/// slash the carrier routes on, so `https:\\host\v1\chat` records
/// `/v1/chat` and a request spelled either way replays the other's cassette;
/// an encoded byte is left alone, since `%5C` is a backslash to the provider
/// and not a separator. Other schemes keep their path verbatim after `//`,
/// which is the only spelling that gives them an authority. For the schemes
/// a parser always reads with an authority the separators are optional, as
/// they are to the parser: `https:host/v1` is a request to `host` and routes
/// on `/v1`.
/// A fragment is not part of the request: everything from the first `#` is
/// dropped before the path is read, so `https://host/v1#local` routes on
/// `/v1` and the fragment reaches neither a recorded path nor a miss message,
/// while `%23` — an encoded `#`, the provider's byte — stays where it is.
/// Before any of that a URL is read as a parser reads it: C0 control bytes and
/// spaces trimmed from both ends, and tab, line feed, and carriage return
/// removed everywhere. A byte the parser keeps is kept here too — a space
/// before the `?` is interior to the URL, so it stays in the path the
/// carrier acted on, and two paths the carrier tells apart stay two routes.
/// So ` https://user:pw@host/v1` and
/// `https:\t//user:pw@host/v1` — which a parser sends to `host` with that
/// userinfo — route on `/v1`, `ht\u{1}tps://user:pw@host/v1` routes on `/`, and
/// none of them ever routes on its own spelling. A spelling that claims an
/// authority — `//` after the
/// colon, or a special scheme — and still cannot be read routes on `/` and
/// nothing else: its text may carry userinfo, which no recorded path or miss
/// message may hold. A leading `//` with no scheme at all is an authority
/// too — the authority ends at its first slash — so `//user:pw@host/v1`
/// routes on `/v1` and its userinfo stays out of the path the same way.
/// Any other spelling without an authority — a path, or a scheme a parser
/// reads literally — comes back as it came.
/// A cassette this engine writes is keyed by path alone and is not replayable
/// by the previous engine's reader, which looked a request up by its absolute
/// URL; keep a legacy fixture apart until compatibility is verified.
#[must_use]
pub fn path_of(url: &str) -> Cow<'_, str> {
    if needs_cleaning(url) {
        return Cow::Owned(path_of(&cleaned_url(url)).into_owned());
    }
    let without_fragment = url.split('#').next().unwrap_or(url);
    let without_query = without_fragment
        .split('?')
        .next()
        .unwrap_or(without_fragment);
    if let Some(after_authority) = without_query.strip_prefix("//") {
        return Cow::Borrowed(path_after_authority(after_authority, false));
    }
    let Some((scheme, rest)) = without_query.split_once(':') else {
        return Cow::Borrowed(without_query);
    };
    let backslash_is_slash = is_special_scheme(scheme);
    let claims_authority = backslash_is_slash || rest.starts_with("//");
    let Some(after_authority) = authority_rest(scheme, rest, backslash_is_slash) else {
        return if claims_authority {
            Cow::Borrowed("/")
        } else {
            Cow::Borrowed(without_query)
        };
    };
    let path = path_after_authority(after_authority, backslash_is_slash);
    if !backslash_is_slash || !path.contains('\\') {
        return Cow::Borrowed(path);
    }
    Cow::Owned(path.replace('\\', "/"))
}

/// The path once an authority has been read: everything from its first
/// separator, or `/` when the authority ends the string.
///
/// For the special schemes a backslash is a separator too, as it is to the
/// parser; for any other spelling only a slash ends the authority. The
/// authority itself is never returned, so a userinfo it carried stays out of
/// the result the same way the path reader's other branches keep it out.
fn path_after_authority(after_authority: &str, backslash_is_slash: bool) -> &str {
    let end = if backslash_is_slash {
        after_authority.find(['/', '\\'])
    } else {
        after_authority.find('/')
    };
    end.map_or("/", |at| after_authority.get(at..).unwrap_or("/"))
}

/// The route a legacy recording is keyed on, and a legacy request is looked
/// up by: the URL up to its `?`, read as a path.
///
/// The previous recorder wrote its key as the URL up to the `?`, so that is
/// the text [`path_of`] reads for it — a space at the end of the path is
/// trailing there, and trimmed as [`legacy_key_of`] trims it for the key, so
/// the stored and the live side of a legacy lookup agree. The live path
/// reader reads the whole URL instead and keeps the space, since that is the
/// byte the carrier acted on; the two readings are kept apart so each stays
/// true to its own input.
pub(crate) fn legacy_route(url: &str) -> Cow<'_, str> {
    path_of(url.split('?').next().unwrap_or(url))
}

/// Whether a URL carries a byte a parser removes before it reads anything:
/// a C0 control byte or a space at either end, or a tab, line feed, or
/// carriage return anywhere.
///
/// The signal that the raw spelling and the cleaned one differ. It is what
/// the path reader and the legacy key both ask, so they agree on which of
/// the two each of them reads.
fn needs_cleaning(url: &str) -> bool {
    url.starts_with(|c: char| c <= ' ')
        || url.ends_with(|c: char| c <= ' ')
        || url.contains(['\t', '\n', '\r'])
}

/// `url` as a parser reads it: C0 control bytes and spaces trimmed from both
/// ends, and tab, line feed, and carriage return removed everywhere.
///
/// Only the bytes a parser removes unconditionally; nothing else is decoded
/// or normalized here, so the path that follows is still the client's own
/// spelling of it. The raw spelling is never replaced by it: the key keeps
/// the raw text, and only the path is read from the cleaned one.
fn cleaned_url(url: &str) -> String {
    url.trim_matches(|c: char| c <= ' ')
        .chars()
        .filter(|c| !matches!(c, '\t' | '\n' | '\r'))
        .collect()
}

/// What follows the scheme's separators — the authority and then the path —
/// for a URL that has an authority, or `None` when it has none to read.
///
/// A special scheme's separators are any run of `/` and `\\`, and may be none
/// at all: the parser reads `https:host/v1` as a request to `host`. Any other
/// scheme has an authority only behind exactly `//`, and `scheme:path`
/// without it is a path of its own, which the caller returns as it came.
fn authority_rest<'a>(scheme: &str, rest: &'a str, backslash_is_slash: bool) -> Option<&'a str> {
    if !is_scheme(scheme) {
        return None;
    }
    if backslash_is_slash {
        return Some(rest.trim_start_matches(['/', '\\']));
    }
    rest.strip_prefix("//")
}

/// The spelling a recording the previous recorder made is matched by, beyond
/// its path: its URL as that recorder saved it, up to the `?`, with the scheme
/// and host folded to lowercase and every other byte as it was.
///
/// That recorder saved a request's URL up to its `?` — userinfo, authority,
/// the separators before it, the path's own spelling (`https://host` and
/// `https://host/` were two strings), and any fragment that came before the
/// query — and looked the request up by that same string. The key is that
/// string, folded only where a URL parser is case-insensitive, so two
/// recordings it told apart stay two recordings, and a request spelled in any
/// case for its scheme or host still finds the recording made for it. The test
/// for "legacy" is the spelling itself — a scheme followed by an authority,
/// `//` or, for the special schemes, nothing at all — never a marker inside
/// the text, since a fragment could sit in a saved query *value*
/// (`tag=one#note`) and a tab could sit in the scheme.
///
/// A spelling that needs cleaning — a tab in the scheme, a space at either
/// end — is a URL to the path reader once cleaned, so the key must not say
/// path-only for it: the key is the raw spelling, up to the `?`, unfolded.
/// Only a request spelled the very same way matches it, as the previous
/// engine's raw compare matched, and one spelled cleanly for another host
/// never does.
/// The decision is made on that pre-query spelling alone, the text the key
/// covers, as it is made for a recorded path: a space that lives only in the
/// query is not part of the key and must not turn a foldable request raw.
///
/// `None` is a path-only spelling — no scheme, or a scheme a parser reads
/// literally without `//` — which routes wherever it is replayed: such a
/// recording is never held to a key, and a request so spelled is never
/// matched by one. Computed the same way for a recorded `when.path` at index
/// time and for the request's URL at lookup time; a legacy candidate stands
/// only while the two strings are equal.
pub(crate) fn legacy_key_of(url: &str) -> Option<String> {
    let before_query = url.split('?').next().unwrap_or(url);
    if needs_cleaning(before_query) && legacy_key_of(&cleaned_url(before_query)).is_some() {
        return Some(before_query.to_string());
    }
    let (scheme, rest) = before_query.split_once(':')?;
    if !is_scheme(scheme) {
        return None;
    }
    if !is_special_scheme(scheme) {
        return rest.starts_with("//").then(|| before_query.to_string());
    }
    let after_separators = rest.trim_start_matches(['/', '\\']);
    let separators = rest
        .get(..rest.len().saturating_sub(after_separators.len()))
        .unwrap_or("");
    let authority_end = after_separators
        .find(['/', '#', '\\'])
        .unwrap_or(after_separators.len());
    let authority = after_separators.get(..authority_end).unwrap_or("");
    let remainder = after_separators.get(authority_end..).unwrap_or("");
    let (userinfo, host) = authority.rsplit_once('@').map_or_else(
        || (String::new(), authority),
        |(userinfo, host)| (format!("{userinfo}@"), host),
    );
    Some(format!(
        "{}:{separators}{userinfo}{}{remainder}",
        scheme.to_ascii_lowercase(),
        host.to_ascii_lowercase()
    ))
}

/// The origin of `url` — its scheme and host, with any port but the scheme's
/// default — when it has one, as a lowercase string with the userinfo left
/// out.
///
/// The part of a destination a carrier acts on and a cassette may keep. A
/// userinfo never enters a file, so it is left out here rather than scrubbed
/// later. The scheme's default port — `:443` for `https`, `:80` for `http`,
/// and so on — is dropped, since the carrier treats it as no port at all and
/// a recording made against `a.example` is a recording made against
/// `a.example:443`; any other port stays and keeps the destination apart.
/// For the special schemes a backslash ends the authority as it does to the
/// parser; for any other scheme it is an ordinary byte, part of a password or
/// a path, so the authority runs on to the next slash and the userinfo is cut
/// at its `@` as usual. A host whose port is not a number — what a userinfo
/// fragment cut short by a backslash looks like — is no destination at all,
/// so nothing of it is recorded. `None` for a path-only spelling, which names
/// no host, and for a URL read as a parser reads it after cleaning.
pub(crate) fn origin_of(url: &str) -> Option<String> {
    let before_query = url.split('?').next().unwrap_or(url);
    let before_query = if needs_cleaning(before_query) {
        cleaned_url(before_query)
    } else {
        before_query.to_string()
    };
    let (scheme, rest) = before_query.split_once(':')?;
    if !is_scheme(scheme) {
        return None;
    }
    let backslash_is_slash = is_special_scheme(scheme);
    let after_authority = authority_rest(scheme, rest, backslash_is_slash)?;
    let authority_end = after_authority
        .find(|c| c == '/' || c == '#' || (backslash_is_slash && c == '\\'))
        .unwrap_or(after_authority.len());
    let authority = after_authority.get(..authority_end).unwrap_or("");
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    let (host, port) = split_host_port(host)?;
    let port = port.filter(|port| *port != default_port(scheme).unwrap_or(""));
    let scheme = scheme.to_ascii_lowercase();
    Some(
        match port {
            Some(port) => format!("{scheme}://{host}:{port}"),
            None => format!("{scheme}://{host}"),
        }
        .to_ascii_lowercase(),
    )
}

/// `host` split from its port, for an authority read up to its last `@`.
///
/// An `IPv6` literal is bracketed, so its colons are the host's own and the
/// port is what follows the closing bracket; any other host takes everything
/// after its last colon as the port. A port that is not all digits is no
/// port — the host is not a destination a carrier could reach — and answers
/// `None`.
fn split_host_port(host: &str) -> Option<(&str, Option<&str>)> {
    if host.starts_with('[') {
        let close = host.find(']')?;
        let port = host.get(close..).and_then(|rest| rest.strip_prefix("]:"));
        return Some((&host[..=close], port));
    }
    Some(match host.rsplit_once(':') {
        Some((host, port)) if port.bytes().all(|byte| byte.is_ascii_digit()) => (host, Some(port)),
        Some((_, _)) => return None,
        None => (host, None),
    })
}

/// The port a scheme means when none is spelled.
///
/// The special schemes' registered ports, as a carrier drops them on the way
/// to the wire. Any other scheme spells every port it means, so it names no
/// default and none is dropped.
fn default_port(scheme: &str) -> Option<&'static str> {
    match scheme.to_ascii_lowercase().as_str() {
        "https" | "wss" => Some("443"),
        "http" | "ws" => Some("80"),
        "ftp" => Some("21"),
        _ => None,
    }
}

/// Whether `scheme` is one a URL parser reads with backslashes as slashes.
///
/// The five the WHATWG spec calls special, compared without regard to case.
/// Only for these does [`path_of`](path_of) turn a backslash into the
/// slash the carrier routes on; elsewhere a backslash is an ordinary byte.
fn is_special_scheme(scheme: &str) -> bool {
    matches!(
        scheme.to_ascii_lowercase().as_str(),
        "http" | "https" | "ws" | "wss" | "ftp"
    )
}

/// Whether `scheme` can be a scheme at all: not empty, and letters, digits,
/// `+`, `-` and `.` only.
///
/// The RFC 3986 grammar, so a path with a colon in it is not mistaken for a
/// scheme and a rest. Only a text that passes this is read as having an
/// authority at all.
fn is_scheme(scheme: &str) -> bool {
    !scheme.is_empty()
        && scheme
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
}

/// The query pairs of `url` as it spells them, in order, values untouched.
///
/// Splitting on `&` and the first `=` of each pair, with no decoding: the
/// cassette records what the client sent, and replay compares the same
/// spelling. A pair without `=` keeps an empty value.
/// A fragment is not part of the request: everything from the first `#` is
/// dropped first, so `#f?x=1` is a fragment and records no pair, while `%23`
/// stays encoded as the provider's byte.
#[must_use]
pub fn query_pairs(url: &str) -> Vec<(String, String)> {
    pairs_after(url.split('#').next().unwrap_or(url))
}

/// The query pairs of `url` as the previous recorder read them: everything
/// after the first `?`, wherever it sits, inside a fragment included.
///
/// A cassette that recorder wrote keeps the pairs it read this way, so a
/// replay of a recording whose path carried a fragment reads the request the
/// same way and the saved pairs still constrain it, instead of the request
/// losing them to the fragment and missing a route it always matched. No
/// other lookup uses this spelling: a fragment is not part of a request.
pub(crate) fn legacy_query_pairs(url: &str) -> Vec<(String, String)> {
    pairs_after(url)
}

/// The pairs of the text after its first `?`, split on `&` and the first `=`
/// of each pair, with no decoding.
///
/// The one reading both spellings share, so a pair means the same thing
/// wherever it was cut from the URL. A pair without `=` keeps an empty
/// value, and an empty segment is not a pair.
fn pairs_after(text: &str) -> Vec<(String, String)> {
    text.split_once('?')
        .map_or_else(Default::default, |(_, query)| {
            query
                .split('&')
                .filter(|pair| !pair.is_empty())
                .map(|pair| match pair.split_once('=') {
                    Some((name, value)) => (name.to_string(), value.to_string()),
                    None => (pair.to_string(), String::new()),
                })
                .collect::<Vec<(String, String)>>()
        })
}

/// The query pairs of `url` as a cassette records them.
///
/// Sensitive values replaced by [`CASSETTE_KEY`], everything else verbatim and
/// in URL order.
/// A miss message spells these names and elides every value, so no query
/// value reaches an error.
#[must_use]
pub fn scrubbed_query(url: &str) -> Vec<Pair> {
    query_pairs(url)
        .into_iter()
        .map(|(name, value)| Pair {
            value: if is_sensitive_query(&name) {
                CASSETTE_KEY.to_string()
            } else {
                value
            },
            name,
        })
        .collect()
}

/// The request-header pairs a cassette keeps from `headers`: the request
/// allowlist, after the forbidden-name pass.
///
/// A credential-bearing header never enters the result whatever its name
/// spells, so the file cannot carry one for the safety scan to find.
/// A header on the allowlist whose name is forbidden — a leak in the recording
/// rule — is dropped by the same pass, and so is one the host marked
/// [`sensitive`](Header::sensitive): the mark is the host's own word that the
/// value is a credential, and the cassette honours it over the name.
#[must_use]
pub fn keep_request_headers(headers: &[Header]) -> Vec<Pair> {
    headers
        .iter()
        .filter(|header| {
            !header.sensitive
                && REQUEST_HEADER_ALLOWLIST.contains(&header.name.to_ascii_lowercase().as_str())
                && !is_forbidden_header(&header.name)
        })
        .map(pair_of)
        .collect()
}

/// The response-header pairs a cassette keeps from `response`.
///
/// The response allowlist, nothing else; the response itself is read, never
/// rewritten, since a recording transport forwards it.
/// The header-list form is [`keep_response_header_pairs`], for a recorder that
/// has not built the response yet.
#[must_use]
pub fn keep_response_headers(response: &TransportResponse) -> Vec<Pair> {
    keep_response_header_pairs(&response.headers)
}

/// The response-header pairs a cassette keeps from `headers`: the response
/// allowlist, nothing else.
///
/// The header-list form, for a recorder that reads a response's body before it
/// has a [`TransportResponse`] to hand over.
/// Names are compared without regard to case, so a provider's `Content-Type` is
/// kept as readily as `content-type`, and a header the host marked
/// [`sensitive`](Header::sensitive) is dropped whatever its name, as on the
/// request side.
#[must_use]
pub fn keep_response_header_pairs(headers: &[Header]) -> Vec<Pair> {
    headers
        .iter()
        .filter(|header| {
            !header.sensitive
                && RESPONSE_HEADER_ALLOWLIST.contains(&header.name.to_ascii_lowercase().as_str())
        })
        .map(pair_of)
        .collect()
}

/// Redact real data, never invent data: apply the scrub policy to a recorded
/// exchange set.
///
/// Three passes, in order: response headers are filtered to the allowlist
/// (request headers were never recorded beyond it); forbidden request-header
/// names and sensitive query values are removed or rewritten; and
/// provider-generated ids are renamed to deterministic placeholders
/// **consistently across the whole file** — an id the engine copies from one
/// response into a later request keeps matching after the rename.
/// The order matters because the rename table is built from the response
/// bodies after the allowlist pass, so a dropped header can never contribute
/// an id. Each pass reads only what the earlier ones left, so a cassette
/// scrubbed twice reads the same as once.
pub fn scrub(interactions: &mut [Interaction]) {
    filter_response_headers(interactions);
    scrub_request_pairs(interactions);
    let renames = collect_id_renames(interactions);
    apply_id_renames(interactions, &renames);
}

/// Whether a scheme at `at` stands at the start of its own word.
///
/// True at the start of the text, after any byte that is not a word
/// character, and after a two-byte escape — `\n`, `\t`, `\r` — whose
/// letter is a word character to a naive check but is how a quoted JSON
/// or YAML string writes the whitespace that ended the previous word.
/// `unbearable` fails here; `\nbearer` passes.
fn scheme_delimited_before(lowercase: &str, at: usize) -> bool {
    let bytes = lowercase.as_bytes();
    let Some(before) = at.checked_sub(1) else {
        return true;
    };
    let Some(&b) = bytes.get(before) else {
        return true;
    };
    if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
        return matches!(
            (before.checked_sub(1).and_then(|at| bytes.get(at)), b),
            (Some(b'\\'), b'n' | b't' | b'r')
        );
    }
    true
}

/// Where the credential after an authentication scheme starts, if one does.
///
/// A scheme names a credential only when whitespace separates them: real
/// whitespace, or the two bytes a JSON or YAML string writes for it —
/// `\n`, `\t`, `\r` — since response text lives inside a quoted string
/// where a literal newline cannot appear and the escape is how the
/// separator reaches the file. The whole run of separators is consumed,
/// literal and escaped alike, up to the first byte that is neither: a
/// header padded past one space is followed by its credential, not by the
/// padding. Answers the offset of the first byte after that run, or
/// `None` when the scheme is followed by anything else — the end of the
/// text, a quote, another word.
fn scheme_whitespace_then(lowercase: &str, at: usize) -> Option<usize> {
    let bytes = lowercase.as_bytes();
    let mut cursor = at;
    loop {
        if bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
            cursor = cursor.saturating_add(1);
        } else if matches!(bytes.get(cursor), Some(b'\\'))
            && matches!(
                bytes.get(cursor.saturating_add(1)),
                Some(b'n' | b't' | b'r')
            )
        {
            cursor = cursor.saturating_add(2);
        } else {
            break;
        }
    }
    (cursor > at).then_some(cursor)
}

/// Whether the run of base64 after `at` decodes to a `Basic` credential.
///
/// The scheme word alone is prose ("a basic example") in a way `Bearer`
/// never is, so the word is not enough. A `Basic` header carries the
/// standard base64 of a user name and a password with a colon between
/// them, so the run is a credential only when it decodes to that shape: a
/// whole number of four-character groups, padding at the end alone, and a
/// decoded `:` with at least one byte ahead of it as the user name.
/// `dTpw` — `u:p` — is a credential at four characters, while `example`
/// and `authentication` are words a sentence's `basic` sits beside: one
/// is no whole group and neither decodes to a colon. A run that is no
/// base64 at all is the word in a sentence, and not a finding.
/// The run is measured on the folded text and read from `text`, as it
/// came: the scheme is matched without case, but a base64 payload is not —
/// `dTpw` and `dtpw` decode to different bytes.
fn basic_credential_at(lowercase: &str, text: &str, at: usize) -> bool {
    let bytes = lowercase.as_bytes();
    let mut end = at;
    while bytes
        .get(end)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'='))
    {
        end = end.saturating_add(1);
    }
    let Some(run) = text.get(at..end) else {
        return false;
    };
    let Some(decoded) = base64_decoded(run) else {
        return false;
    };
    decoded
        .iter()
        .position(|byte| *byte == b':')
        .is_some_and(|colon| colon > 0)
}

/// `run` as the bytes standard base64 decodes it to, `None` when it is no
/// standard base64.
///
/// The scanner's own reader, spelled here the way the document
/// attachments' encoder is: the `base64` crate is optional, and a cassette
/// is scanned in a build that does not have it. Four-character groups over
/// the standard alphabet with `=` padding at the end of the run, up to two
/// of them; anything else — a character outside the alphabet, a length
/// that is no whole number of groups, data after the padding — answers
/// `None`. The bits a padded group leaves unused are not read: the scan
/// reads text a provider sent, and a credential is still a credential
/// however its encoder spelled the last group.
fn base64_decoded(run: &str) -> Option<Vec<u8>> {
    let bytes = run.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut decoded = Vec::with_capacity(bytes.len().saturating_div(4).saturating_mul(3));
    for group in bytes.chunks(4) {
        let [first, second, third, fourth] = group else {
            return None;
        };
        let padding = match (*third, *fourth) {
            (b'=', b'=') => 2,
            (_, b'=') => 1,
            _ => 0,
        };
        let first = u32::from(base64_sextet(*first)?);
        let second = u32::from(base64_sextet(*second)?);
        let third = match padding {
            2 => 0,
            _ => u32::from(base64_sextet(*third)?),
        };
        let fourth = match padding {
            0 => u32::from(base64_sextet(*fourth)?),
            _ => 0,
        };
        let triple = (first << 18) | (second << 12) | (third << 6) | fourth;
        let carried = 3usize.saturating_sub(padding);
        for octet in [triple >> 16, triple >> 8, triple]
            .into_iter()
            .take(carried)
        {
            decoded.push(u8::try_from(octet & 0xff).ok()?);
        }
    }
    Some(decoded)
}

/// The six bits one character of the standard base64 alphabet stands for.
///
/// `None` for a byte outside the alphabet, which a run carrying one is no
/// standard base64 at all.
fn base64_sextet(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte.saturating_sub(b'A')),
        b'a'..=b'z' => Some(byte.saturating_sub(b'a').saturating_add(26)),
        b'0'..=b'9' => Some(byte.saturating_sub(b'0').saturating_add(52)),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Scan cassette text for anything that must never be committed.
///
/// Returns one violation message per finding — forbidden header names,
/// bearer and basic credentials, and the well-known shapes of OpenAI,
/// Google, AWS, `GitHub`, and Slack bot tokens. A key shape that begins
/// mid-token — inside one of the multi-KiB
/// base64 signature blobs thinking models attach — is not a finding: that is
/// payload coincidence, not a credential. A key shape at the start of its
/// token is a finding at any length, because a real credential always
/// arrives delimited (a JSON value, a header, a query parameter), never as
/// the tail of a longer word. A `bearer` or `basic` scheme counts with real
/// whitespace after it or with the `\n`/`\t`/`\r` a quoted JSON or YAML
/// string writes in its place — a header value may legally carry a tab,
/// and a JSON body carries every newline escaped, so a needle that
/// assumed a literal space missed both. The whole run of separators is
/// consumed, so padding past one space hides nothing. `basic` additionally
/// requires the credential the scheme carries — the base64 of a
/// `user:password` — since the word is ordinary English ("a basic
/// example") where `bearer` is not. The
/// committed-corpus meta-test fails on any non-empty result.
/// A finding names the shape, the token's prefix, and the token's length —
/// never the token itself. The message ends up in a write's error and in a
/// host's log, which must not carry the very thing the cassette was refused
/// for; whoever holds the cassette text can find the token by its prefix.
#[must_use]
pub fn scan_for_secrets(text: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let lowercase = text.to_ascii_lowercase();
    for forbidden in FORBIDDEN_HEADERS
        .iter()
        .copied()
        .chain(std::iter::once("x-amz-security-token"))
    {
        let needle = format!("name: {forbidden}");
        if lowercase.contains(&needle) {
            violations.push(format!("forbidden header {forbidden:?} present"));
        }
    }
    for (scheme, what) in [("bearer", "bearer token"), ("basic", "basic credential")] {
        let mut from = 0;
        while let Some(found) = lowercase.get(from..).and_then(|rest| rest.find(scheme)) {
            let after = from.saturating_add(found).saturating_add(scheme.len());
            let delimited = scheme_delimited_before(&lowercase, after.saturating_sub(scheme.len()));
            let Some(token_start) = scheme_whitespace_then(&lowercase, after) else {
                from = after;
                continue;
            };
            let credential = if scheme == "basic" {
                basic_credential_at(&lowercase, text, token_start)
            } else {
                true
            };
            if delimited && credential {
                violations.push(format!("{what} present"));
                break;
            }
            from = after;
        }
    }
    for (needle, what, minimum) in [
        ("sk-", "OpenAI-style key", 16),
        ("AIza", "Google-style key", 16),
        ("AKIA", "AWS-style key", 16),
        ("ghp_", "GitHub token", 20),
        ("github_pat_", "GitHub fine-grained token", 20),
        ("xoxb-", "Slack bot token", 20),
    ] {
        let mut from = 0;
        while let Some(found) = text.get(from..).and_then(|rest| rest.find(needle)) {
            let needle_start = from.saturating_add(found);
            let start = needle_start.saturating_add(needle.len());
            let mid_token = text
                .as_bytes()
                .get(needle_start.wrapping_sub(1))
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-');
            if mid_token {
                from = start;
                continue;
            }
            let run: String = text.get(start..).map_or_else(Default::default, |rest| {
                rest.chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                    .collect()
            });
            if run.len() >= minimum {
                violations.push(format!(
                    "{what} present ({needle} and {} more characters, withheld)",
                    run.len()
                ));
                break;
            }
            from = start;
        }
    }
    violations
}

/// Drop every response header outside the allowlist.
///
/// `content-type` and `retry-after` are load-bearing for replay (the SSE parser
/// keys off the first, the retry machinery parses the second); every other
/// header a provider sends is noise at best and a leak at worst.
/// A recording that left response headers out keeps them out.
fn filter_response_headers(interactions: &mut [Interaction]) {
    for interaction in interactions {
        if let Some(headers) = interaction.then.header.take() {
            interaction.then.header = Some(
                headers
                    .into_iter()
                    .filter(|pair| {
                        RESPONSE_HEADER_ALLOWLIST.contains(&pair.name.to_ascii_lowercase().as_str())
                    })
                    .collect(),
            );
        }
    }
}

/// Remove forbidden request headers and rewrite sensitive query values.
///
/// The recording rule only ever captured the request allowlist, so this pass is
/// the belt to that braces: a forbidden name found here means the allowlist
/// leaked, and the safety scan flags the file as well.
/// Sensitive query values are rewritten rather than dropped because replay
/// matches them.
fn scrub_request_pairs(interactions: &mut [Interaction]) {
    for interaction in interactions {
        if let Some(headers) = interaction.when.header.take() {
            interaction.when.header = Some(
                headers
                    .into_iter()
                    .filter(|pair| !is_forbidden_header(&pair.name))
                    .collect(),
            );
        }
        if let Some(queries) = interaction.when.query_param.take() {
            interaction.when.query_param = Some(
                queries
                    .into_iter()
                    .map(|mut pair| {
                        if is_sensitive_query(&pair.name) {
                            pair.value = CASSETTE_KEY.to_string();
                        }
                        pair
                    })
                    .collect(),
            );
        }
    }
}

/// Build the file-wide rename table for provider-generated ids.
///
/// Ids are discovered in first-appearance order across all response bodies
/// (where the provider mints them) and mapped to `<prefix>cassette_<n>` —
/// deterministic across recordings of the same scenario, unique within the
/// file.
/// Discovery happens before any rewrite, so the table is built from the
/// original bytes.
fn collect_id_renames(interactions: &[Interaction]) -> Vec<(String, String)> {
    let mut renames = Vec::new();
    for interaction in interactions {
        if let Some(body) = &interaction.then.body {
            for id in scan_generated_ids(body) {
                if !renames.iter().any(|(from, _)| *from == id) {
                    let prefix = GENERATED_ID_PREFIXES
                        .iter()
                        .find(|prefix| id.starts_with(**prefix))
                        .unwrap_or(&"");
                    let to = format!("{prefix}cassette_{}", renames.len().saturating_add(1));
                    renames.push((id, to));
                }
            }
        }
    }
    renames
}

/// Apply the rename table everywhere an id can travel in the file.
///
/// Bodies on both sides (the response that minted the id, the request that
/// echoed it back), the request path, and every recorded pair value — a
/// provider that puts a generated id in a URL path or query keeps the whole
/// exchange consistent under the rename, so replay's byte matching survives
/// the scrub. Each text is rewritten in a single pass
/// ([`rename_ids_in_text`]), so placeholders can never be rescanned and
/// one-to-one mappings stay one-to-one.
fn apply_id_renames(interactions: &mut [Interaction], renames: &[(String, String)]) {
    for interaction in interactions {
        let mut texts = vec![
            interaction.when.body.as_mut(),
            interaction.then.body.as_mut(),
            interaction.when.path.as_mut(),
        ];
        for pairs in [
            interaction.when.header.as_mut(),
            interaction.when.query_param.as_mut(),
        ]
        .into_iter()
        .flatten()
        {
            for pair in pairs {
                texts.push(Some(&mut pair.value));
            }
        }
        for text in texts.into_iter().flatten() {
            *text = rename_ids_in_text(text, renames);
        }
    }
}

/// The byte class an id is made of — the single definition shared by discovery
/// and replacement, so the two can never disagree about what a token is.
///
/// ASCII word characters only: a preceding multi-byte character's
/// continuation byte falls outside the class, which is exactly the boundary
/// semantics the id grammar needs. The class is a predicate on bytes, so no
/// UTF-8 sequence ever looks like part of an id.
fn is_id_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
}

/// Rewrite one text by replacing whole id tokens, longest match first.
///
/// A single left-to-right pass over the original text: at each character
/// boundary, the longest source id that starts *and* ends at a token
/// boundary wins; every other byte is copied verbatim. Three properties
/// sequential `replace` calls cannot give: a placeholder written earlier in
/// the pass is never itself rescanned, a shorter id that prefixes a longer
/// one (`msg_ab` inside `msg_abcd`) never corrupts the longer token, and an
/// id-shaped suffix inside a longer client word (`msg_ab` inside
/// `foomsg_ab`) is never touched — the scrubbed request must stay
/// byte-identical to what the replay client sends.
fn rename_ids_in_text(text: &str, renames: &[(String, String)]) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        let matched = renames
            .iter()
            .filter(|(from, _)| {
                text.get(i..)
                    .is_some_and(|rest| rest.starts_with(from.as_str()))
                    && (i == 0 || !bytes.get(i.wrapping_sub(1)).is_some_and(|b| is_id_byte(*b)))
                    && !bytes
                        .get(i.saturating_add(from.len()))
                        .is_some_and(|b| is_id_byte(*b))
            })
            .max_by_key(|(from, _)| from.len());
        if let Some((from, to)) = matched {
            out.push_str(to);
            i = i.saturating_add(from.len());
        } else {
            let step = text
                .get(i..)
                .and_then(|rest| rest.chars().next())
                .map_or(1, char::len_utf8);
            let end = i.saturating_add(step).min(bytes.len());
            if let Some(piece) = text.get(i..end) {
                out.push_str(piece);
            }
            i = end;
        }
    }
    out
}

/// Extract provider-generated ids from one body, in appearance order.
///
/// A hand-rolled scan rather than a regex: the id grammar is a known prefix
/// followed by word characters, and the policy (which prefixes, what
/// replacement) belongs in named constants a reader can find. An id is only
/// discovered as a whole token — the same leading and trailing boundaries
/// [`rename_ids_in_text`] enforces — so an id-shaped suffix inside a longer
/// word never enters the rename table and the placeholder numbering stays
/// independent of prose.
fn scan_generated_ids(body: &str) -> Vec<String> {
    let mut ids = Vec::new();
    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let at_boundary = i == 0 || !bytes.get(i.wrapping_sub(1)).is_some_and(|b| is_id_byte(*b));
        let prefix = body.get(i..).and_then(|remaining| {
            GENERATED_ID_PREFIXES
                .iter()
                .find(|prefix| remaining.starts_with(**prefix))
        });
        if at_boundary && let Some(prefix) = prefix {
            let id_start = i;
            let mut end = i.saturating_add(prefix.len());
            while end < bytes.len() && bytes.get(end).is_some_and(|b| is_id_byte(*b)) {
                end = end.saturating_add(1);
            }
            if end > i.saturating_add(prefix.len())
                && let Some(id) = body.get(id_start..end)
            {
                let id = id.to_string();
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            i = end;
        } else {
            i = i.saturating_add(
                body.get(i..)
                    .and_then(|rest| rest.chars().next())
                    .map_or(1, char::len_utf8),
            );
        }
    }
    ids
}
