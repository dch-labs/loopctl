//! A host's window on the wire: every request a provider client sends, the
//! response's head, each frame as it arrived, and one summary at the end.
//!
//! The crate's clients own their exchanges, through the transport seam, so a
//! host that wants
//! the bytes — a debugger asking why a provider answered 400, a telemetry
//! exporter recording what the run actually said — has no other place to
//! stand. [`WireTap`] is that place: a trait the host implements and
//! installs with `with_wire_tap` on any of the six client builders, under
//! the `wire-tap` feature. A client built without a tap behaves exactly as
//! before, and a build without the feature compiles the trait, the
//! builders' field, and the method away.
//!
//! Credentials are redacted here, by name, before the host sees anything:
//! a header named like a credential ([`REDACTED_HEADERS`]) arrives as
//! [`WireHeader::Redacted`], and a query parameter named like a key
//! ([`REDACTED_QUERY_PARAMETERS`]) keeps its name and loses its value.
//! Bodies are passed as received — what to keep of them is the host's
//! policy, not the client's.
//!
//! Every callback of one exchange carries the same [`WireExchangeId`], so a
//! host can join request, response, and frames when two exchanges
//! interleave — a title request beside the run's.

#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use crate::api::error::ApiError;
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
use crate::transport::Method;
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use crate::transport::{Header, TransportRequest};
#[cfg(feature = "wire-tap")]
use std::borrow::Cow;
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
use std::sync::Arc;
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
use std::time::Instant;

#[cfg(feature = "wire-tap")]
/// Header names whose values never reach the host.
///
/// Spellings are the lowercase forms the transport seam stores header
/// names by, so a
/// provider's `Authorization`, `X-Api-Key`, `Api-Key`, `Cookie`,
/// `Set-Cookie`, and `Proxy-Authorization` all arrive
/// [`WireHeader::Redacted`] whatever case the wire carried.
pub const REDACTED_HEADERS: [&str; 6] = [
    "authorization",
    "x-api-key",
    "api-key",
    "cookie",
    "set-cookie",
    "proxy-authorization",
];

#[cfg(feature = "wire-tap")]
/// Query parameter names whose values never reach the host.
///
/// The names stay — a host reading `?model=…&key=[REDACTED]` sees which
/// parameter carried the credential — and the value is replaced by
/// [`REDACTED_QUERY_VALUE`].
pub const REDACTED_QUERY_PARAMETERS: [&str; 6] =
    ["key", "api_key", "apikey", "token", "access_token", "sig"];

#[cfg(feature = "wire-tap")]
/// What a redacted query value reads as.
///
/// Spelled `[REDACTED]` where the credential's value stood in the URL the
/// host sees, with the parameter's name kept beside it so the host can
/// still tell which parameter carried the credential.
pub const REDACTED_QUERY_VALUE: &str = "[REDACTED]";

#[cfg(feature = "wire-tap")]
/// A host's window on the wire: every request a client sends, the
/// response's head, each frame as it arrived, and one summary at the end.
///
/// Installed with a builder's `with_wire_tap` under the `wire-tap` feature;
/// a client without one behaves as it always has. Headers named like a
/// credential and key-like query values are redacted here, by name, before
/// the host sees them. Bodies are passed as received — what to keep of them
/// is the host's policy, not the client's.
///
/// The four callbacks arrive in order for one exchange —
/// [`on_request`](Self::on_request) once, [`on_response`](Self::on_response)
/// once the head is in hand, [`on_chunk`](Self::on_chunk) per frame or once
/// for a whole body, [`on_exchange_end`](Self::on_exchange_end) exactly
/// once — and all carry the same [`WireExchangeId`]. A host that keeps
/// per-exchange state keys it by that id; the client never reuses an id.
pub trait WireTap: Send + Sync {
    /// The request about to leave, its body the exact bytes to be sent.
    ///
    /// Fires once per exchange, before the send, with the head as the client
    /// built it — credential headers and key-like query values redacted —
    /// and the body serialized in the client rather than in the transport,
    /// so what the host sees is exactly what leaves.
    fn on_request(&self, exchange: WireExchangeId, head: WireRequestHead<'_>);

    /// The response's status line and headers, with the time since the send.
    ///
    /// Fires once the head is in hand, before any of the body is read, for a
    /// success and a failure alike; the latency runs from the request's send
    /// to this moment, so a host can separate a slow server from a slow
    /// stream.
    fn on_response(&self, exchange: WireExchangeId, head: WireResponseHead<'_>);

    /// One frame of the body: an SSE event as it arrived, or a non-streaming
    /// body as the client read it.
    ///
    /// Fires once per frame a streaming provider's loop consumes — the
    /// frame's raw lines, not the parsed payload — and once for a body read
    /// whole, including the diagnostic body of a non-2xx answer. Nothing is
    /// redacted here, and what to keep is the host's policy; the two reads
    /// the client bounds arrive bounded, as it read them. A diagnostic body
    /// is read to 8 `KiB` — nothing when `Content-Length` declares more than
    /// that, the first 8 `KiB` otherwise — and a captured SSE frame stops at
    /// its reader's 1 `MiB` bound, the lines from the first that would cross
    /// it left out of the frame.
    fn on_chunk(&self, exchange: WireExchangeId, chunk: WireChunk<'_>);

    /// The exchange is over, however it ended.
    ///
    /// Fires exactly once per exchange, last, after every other callback;
    /// a stream its consumer dropped before the end reports
    /// [`WireOutcome::Cancelled`] here rather than never reporting.
    /// Not fired from a drop that happens while a panic unwinds: a tap
    /// that panicked in an earlier callback is not called again from
    /// there, so a panicking tap never turns into a double panic.
    fn on_exchange_end(&self, exchange: WireExchangeId, summary: WireExchange);
}

#[cfg(feature = "wire-tap")]
/// Joins a host's records of one exchange when exchanges interleave —
/// the title request beside the run's.
///
/// Assigned by the client when the request leaves and carried by every
/// callback of that exchange; unique for the life of the process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WireExchangeId(
    /// The process-wide sequence number, starting at one.
    ///
    /// Opaque to the host beyond joining one exchange's callbacks; the
    /// client never reuses a number, so ids from two clients or two threads
    /// never collide.
    pub u64,
);

#[cfg(feature = "wire-tap")]
/// The request head as the client built it.
///
/// Assembled from the request about to leave, so every value is the
/// wire's own — the method uppercased, the URL as addressed, the headers
/// as applied — except that credential-named headers arrive as
/// [`WireHeader::Redacted`], key-like query values are replaced by
/// [`REDACTED_QUERY_VALUE`], and any userinfo is dropped from the URL.
/// What the transport adds at the send is not among the headers; see
/// [`headers`](Self::headers).
#[derive(Debug)]
pub struct WireRequestHead<'a> {
    /// The HTTP method, uppercased as sent.
    ///
    /// `POST` for every completion exchange and `GET` for the listing
    /// and liveness probes.
    pub method: &'a str,

    /// The URL as addressed, without userinfo, and with key-like query
    /// parameters keeping their names and losing their values
    /// ([`REDACTED_QUERY_PARAMETERS`]).
    ///
    /// The path and every other parameter are the wire's own, so a host
    /// can tell the route and the model apart; only the values that could
    /// be a credential are replaced, [`REDACTED_QUERY_VALUE`] standing
    /// where each was. A `user:password@` prefix on the authority is
    /// dropped whole, wherever the slashes before the authority put it —
    /// it is read as the transport's parser reads it — since it is a
    /// credential riding the URL.
    pub url: Cow<'a, str>,

    /// Every header the client applied, credential-named ones as
    /// [`WireHeader::Redacted`].
    ///
    /// In the order the client applied them, by the name the seam holds
    /// them (lower-cased); the
    /// content type the client adds for a JSON body is among them. The
    /// transport's own additions — a `User-Agent` or `Accept-Encoding`
    /// the HTTP client injects at the send, or the Basic `Authorization`
    /// it derives from a URL's userinfo — ride the request but are not
    /// reported, since the head is built from what the client set.
    pub headers: Vec<(&'a str, WireHeader<'a>)>,

    /// The exact body bytes about to leave.
    ///
    /// Serialized in the client under a live tap, so these are the bytes the
    /// server receives, not a re-serialization of them; empty for a probe.
    pub body: &'a [u8],
}

#[cfg(feature = "wire-tap")]
/// The response head as the client reads it.
///
/// The status and headers as they arrived, read before any of the body is
/// consumed, with credential-named headers redacted and the latency
/// measured from the request's send to this moment.
#[derive(Debug)]
pub struct WireResponseHead<'a> {
    /// The HTTP status code.
    ///
    /// The wire's own three digits, for a success and a failure alike; a
    /// host deciding what to keep can branch on it before reading frames.
    pub status: u16,

    /// Every header, credential-named ones as [`WireHeader::Redacted`].
    ///
    /// In the order the carrier lists them, names lower-cased as the seam
    /// holds them, so a request id or a rate-limit header reads as on the
    /// wire; a name the server sent twice sits with its values together,
    /// not where each sat on the wire, so the wire's own sequence is not
    /// reconstructed here.
    pub headers: Vec<(&'a str, WireHeader<'a>)>,

    /// The time from the request's send to the response head's arrival.
    ///
    /// The time-to-first-byte the host would otherwise have to measure
    /// itself; a stream's own duration is the exchange summary's.
    pub latency: std::time::Duration,
}

#[cfg(feature = "wire-tap")]
/// One frame of a body.
///
/// What one [`WireTap::on_chunk`] hands the host: an
/// SSE frame's raw lines as received, a Bedrock event-stream frame's raw
/// bytes, or a whole non-streaming body.
#[derive(Debug)]
pub struct WireChunk<'a> {
    /// The SSE event's name, parsed for convenience; empty for raw frames
    /// and for a body that is not a stream.
    ///
    /// Anthropic names its frames (`message_start`, `content_block_delta`, …) and the name rides here as the server spelled it.
    /// OpenAI and Gemini frames carry no `event:` line, so a host reads an empty string for them, and a Bedrock frame or a whole body reads the same.
    pub event: &'a str,

    /// The whole frame as received — the `event:` and `data:` lines — or the
    /// body's bytes as the client read them.
    ///
    /// Nothing is parsed out or stripped, so a host that wants the payload decodes the `data:` line itself from the bytes the server sent.
    /// A body that is not a stream arrives in one chunk. An error body is the exception to "whole": it is read to 8 `KiB`, so it arrives empty when `Content-Length` declares more and as its first 8 `KiB` otherwise, and a captured SSE frame past its reader's 1 `MiB` bound arrives as the prefix that fit — the limits [`WireTap::on_chunk`] names.
    pub data: &'a [u8],
}

#[cfg(feature = "wire-tap")]
/// How an exchange ended, as the client saw it.
///
/// The one summary handed to
/// [`WireTap::on_exchange_end`]: the byte counts
/// the client actually moved, the time the whole exchange took, and the
/// outcome, so a host can size and bucket its recordings without tracking
/// frames itself.
#[derive(Debug)]
pub struct WireExchange {
    /// The request body's byte count.
    ///
    /// The exact bytes the request head was handed — so a probe reports
    /// zero — fixed when the exchange opens and reported unchanged.
    /// It is the exact bytes the request head was handed, so a probe reports zero.
    /// It is the exact bytes the request head was handed, so a probe reports zero.
    pub bytes_out: u64,

    /// The response body's byte count: every frame and every whole body the
    /// tap was handed.
    ///
    /// Counted as the frames are reported, so it matches what the host saw rather than what the transport billed.
    /// A consumer that dropped a stream leaves the unread tail uncounted.
    pub bytes_in: u64,

    /// The time from the request's send to the exchange's end.
    ///
    /// The whole exchange, head and body alike, measured to the end
    /// callback; the response head's latency is the first slice of it.
    pub duration: std::time::Duration,

    /// How it ended.
    ///
    /// Completed when the client read what it expected, failed when it
    /// reported an error, cancelled when reading stopped early.
    pub outcome: WireOutcome,
}

/// How an exchange ended, as the client saw it.
///
/// The three ways a tap's last callback can find an exchange: the client
/// read to the end it expected, it reported an error to its caller, or
/// reading stopped before the end because the consumer dropped a stream.
#[cfg(feature = "wire-tap")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireOutcome {
    /// The response was read to the end the client expected.
    ///
    /// The stream's sentinel or end of body arrived and the client finished
    /// with it; a provider that reported an error inside a complete stream
    /// still ends here, the wire having delivered everything.
    Succeeded,

    /// The exchange ended in an error the client reported.
    ///
    /// A transport failure, a non-2xx answer, or a body that would not
    /// parse; the diagnostic body, when there was one, reached the tap first.
    Failed,

    /// The client stopped reading before the end — a stream dropped by its
    /// consumer — so the tail never arrived.
    ///
    /// Reported from the exchange's drop, since no site ends an abandoned stream explicitly.
    /// A host keeping a recording can tell an incomplete one from a failed one by this variant alone.
    Cancelled,
}

#[cfg(feature = "wire-tap")]
/// A header's value, or the fact of one.
///
/// Bytes, the shape the tap has always handed over, though the seam holds
/// a header's value as a string: the host decodes what it can.
#[derive(Debug)]
pub enum WireHeader<'a> {
    /// The header was present; its value is a credential and stays here.
    ///
    /// The name is kept so the host can see which credential the client
    /// sent; the value never leaves the client.
    Redacted,

    /// The header's bytes as sent or received.
    ///
    /// Borrowed from the client's own header for the length of the callback;
    /// a host that keeps a copy copies it there.
    Value(&'a [u8]),
}

/// Whether a header's value is redacted before the host sees it: by name,
/// or because the client marked the value sensitive.
///
/// The name comparison ignores case and is spelled against [`REDACTED_HEADERS`].
/// The sensitive flag is the one providers already set on their credential headers, so a client that marks a new credential redacts it here without a list change.
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
fn is_redacted(header: &Header) -> bool {
    header.sensitive || REDACTED_HEADERS.contains(&header.name.to_ascii_lowercase().as_str())
}

/// The headers as the host sees them, credential-named ones redacted.
///
/// The one place a head's headers pass through, so the request and the
/// response heads redact by the same rule: a credential name or a value the
/// client marked sensitive becomes [`WireHeader::Redacted`], every other
/// value is passed as bytes.
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
fn redacted_headers(headers: &[Header]) -> Vec<(&str, WireHeader<'_>)> {
    headers
        .iter()
        .map(|header| {
            let seen = if is_redacted(header) {
                WireHeader::Redacted
            } else {
                WireHeader::Value(header.value.as_bytes())
            };
            (header.name.as_str(), seen)
        })
        .collect()
}

/// The URL as the host sees it: no userinfo, and every key-like query
/// parameter keeps its name and loses its value; a URL with neither is
/// borrowed as is.
///
/// Only the authority's userinfo and the query are examined — the path and
/// any fragment pass through untouched. A parameter without a value is
/// left alone, since there is nothing to hide, and names are compared
/// after their percent-escapes are decoded, so a credential spelled
/// `api%5Fkey` is recognised like `api_key`. Tab, line-feed, and
/// carriage-return characters are dropped first, as the transport's URL
/// parser drops them before addressing anything, so a name the configured
/// string split across one reads here as the name that is sent.
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
fn redacted_url(url: &str) -> Cow<'_, str> {
    let stripped = without_userinfo(url);
    let addressed = if stripped.contains(['\t', '\n', '\r']) {
        Cow::Owned(stripped.replace(['\t', '\n', '\r'], ""))
    } else {
        stripped
    };
    let Some((base, query)) = addressed.as_ref().split_once('?') else {
        return addressed;
    };
    let mut redacted = false;
    let parameters: Vec<String> = query
        .split('&')
        .map(|pair| {
            if let Some((name, _value)) = pair.split_once('=')
                && REDACTED_QUERY_PARAMETERS
                    .iter()
                    .any(|known| *known == decoded_name(name))
            {
                redacted = true;
                return format!("{name}={REDACTED_QUERY_VALUE}");
            }
            pair.to_string()
        })
        .collect();
    if redacted {
        Cow::Owned(format!("{base}?{}", parameters.join("&")))
    } else {
        addressed
    }
}

/// What a URL the transport's parser refuses is reported as.
///
/// Never the string itself: a string that is not a URL cannot be known to
/// be free of a credential, and the transport refuses it anyway.
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
const UNPARSEABLE_URL: &str = "[not a url]";

/// The URL as the client addresses it, with any userinfo dropped.
///
/// Read by the transport's own parser, so the authority is found however
/// the slashes before it are spelled — `https:////user:pass@host` and
/// `https:\\\\user:pass@host` carry userinfo to it as they do to the
/// wire. A URL with none is borrowed as is; one with a `user:password@`
/// prefix is rendered as the parser renders it, without that prefix. A URL
/// the parser refuses is reported as [`UNPARSEABLE_URL`], never echoed.
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
fn without_userinfo(url: &str) -> Cow<'_, str> {
    let Ok(mut parsed) = reqwest::Url::parse(url) else {
        return Cow::Borrowed(UNPARSEABLE_URL);
    };
    if parsed.username().is_empty() && parsed.password().is_none() {
        return Cow::Borrowed(url);
    }
    // Both setters refuse only a URL with no host, which cannot carry
    // userinfo in the first place.
    parsed.set_username("").ok();
    parsed.set_password(None).ok();
    Cow::Owned(parsed.to_string())
}

/// A query parameter's name with its percent-escapes decoded, for the
/// redaction list.
///
/// Only spelled out when the name carries a `%`; an escape that is not
/// two hex digits stays as written, and bytes that do not decode to UTF-8
/// are compared lossily — a name that cannot be read cannot be matched.
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
fn decoded_name(name: &str) -> Cow<'_, str> {
    if !name.contains('%') {
        return Cow::Borrowed(name);
    }
    let mut bytes = name.bytes().peekable();
    let mut decoded: Vec<u8> = Vec::with_capacity(name.len());
    while let Some(byte) = bytes.next() {
        if byte != b'%' {
            decoded.push(byte);
            continue;
        }
        let Some(high) = bytes.next_if(u8::is_ascii_hexdigit) else {
            decoded.push(byte);
            continue;
        };
        let Some(low) = bytes.next_if(u8::is_ascii_hexdigit) else {
            decoded.push(byte);
            decoded.push(high);
            continue;
        };
        let hex = |digit: u8| char::from(digit).to_digit(16).unwrap_or_default();
        decoded.push(u8::try_from((hex(high) << 4) | hex(low)).unwrap_or_default());
    }
    Cow::Owned(String::from_utf8_lossy(&decoded).into_owned())
}

/// The request head as the host sees it.
///
/// Assembles the head the request callback hands the host from the parts
/// the client knows at the send: method, URL, applied headers, and the
/// serialized body, with the URL's key-like query values redacted here.
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
fn request_head<'a>(
    method: &'a str,
    url: &'a str,
    headers: &'a [Header],
    body: &'a [u8],
) -> WireRequestHead<'a> {
    WireRequestHead {
        method,
        url: redacted_url(url),
        headers: redacted_headers(headers),
        body,
    }
}

/// The request's method, upper-cased as the request line spells it.
///
/// The two methods the seam carries, spelled the way a host reading a
/// request head expects them; the tap builds its head from this.
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
fn method_name(method: Method) -> &'static str {
    match method {
        Method::Get => "GET",
        Method::Post => "POST",
    }
}

/// The client's hold on a host tap, or the fact that it holds none.
///
/// Compiled in every build so the hook sites are one shape of code: with
/// the feature off the slot is empty and nothing constructed from it does
/// anything; with the feature on it carries the installed tap's `Arc`
/// into each exchange.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
#[derive(Clone, Default)]
pub(crate) struct WireSlot {
    /// The installed tap, when the host placed one on the builder.
    ///
    /// Shared by every exchange the client opens through an `Arc` clone, so
    /// the host's one tap sees every exchange; absent by default.
    #[cfg(feature = "wire-tap")]
    tap: Option<Arc<dyn WireTap>>,
}

/// One exchange in progress, as the client reports it to the tap.
///
/// Created by [`WireSlot::begin`] and carried through the exchange: the
/// client reports the response head, each frame, and then ends it —
/// [`end_ok`](Self::end_ok) when the exchange completed as expected,
/// [`fail`](Self::fail) with the error it reports to its caller. An
/// exchange dropped without an end reports [`WireOutcome::Cancelled`], the
/// client having stopped reading before the response's tail.
///
/// With the feature off the handle is empty and every method is a no-op,
/// so the hook sites are the same code in both builds.
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
#[derive(Default)]
pub(crate) struct WireTapExchange {
    /// The tap and the id every callback of this exchange carries.
    ///
    /// `None` for a detached exchange — no tap installed, or the feature
    /// off — in which case every report is a no-op and the drop is silent.
    #[cfg(feature = "wire-tap")]
    open: Option<OpenExchange>,
}

/// The live state of one tapped exchange.
///
/// Everything the later callbacks need: who to tell, under which id, when
/// the request left, and how much has moved — kept behind the exchange
/// handle so a hook site never touches it.
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
struct OpenExchange {
    /// The id shared by every callback of this exchange.
    ///
    /// Assigned from the process-wide sequence when the exchange opens.
    /// Carried by every callback, so the host can join request, response, and frames when exchanges interleave.
    /// [`WireExchangeId`] says how it is assigned.
    id: WireExchangeId,

    /// The host's tap.
    ///
    /// The builder's tap, cloned into this exchange so it outlives the
    /// client's slot for the exchange's length.
    tap: Arc<dyn WireTap>,

    /// When the request left, for the latency and the duration.
    ///
    /// Taken as the request callback returns, so it measures the send and
    /// not the head's assembly.
    started: Instant,

    /// The request body's byte count.
    ///
    /// Fixed when the exchange opens; the summary reports it unchanged.
    /// It is the exact bytes the request head was handed, so a probe reports zero.
    bytes_out: u64,

    /// The response bytes handed to the tap so far.
    ///
    /// Grown by every frame and whole body reported, saturating rather
    /// than overflowing; the summary reports the total.
    bytes_in: u64,

    /// Whether the end callback already fired, so a drop never fires it twice.
    ///
    /// Set by an explicit end; a drop that finds it unset reports
    /// [`WireOutcome::Cancelled`] instead.
    ended: bool,
}

/// The source of exchange ids: one sequence for the process, so ids are
/// unique across every client and thread.
///
/// Relaxed ordering is enough: the number only has to be unique, and no callback reads another thread's id to decide anything.
/// No callback reads another thread's id to decide anything; the number only has to be unique.
#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
static NEXT_EXCHANGE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
impl WireSlot {
    /// A client's slot: the tap the host installed on its builder, if any.
    ///
    /// Built by each client's `wire_slot` accessor per request, so the slot
    /// borrows nothing from the client and travels into a stream's generator.
    pub(crate) fn new(tap: Option<Arc<dyn WireTap>>) -> Self {
        Self { tap }
    }

    /// Whether exchanges opened from this slot reach a host.
    ///
    /// The one branch a hook site takes when reading for the tap alone
    /// would cost a body read nobody would see: a live slot is worth a
    /// diagnostic body, an empty one is not.
    #[cfg_attr(not(feature = "anthropic"), allow(dead_code))]
    #[must_use]
    pub(crate) fn is_live(&self) -> bool {
        self.tap.is_some()
    }

    /// Open an exchange as the request leaves, firing the tap's request
    /// callback with the head and body as sent.
    ///
    /// The head is built here from the request the client hands the
    /// transport — method, URL, headers, and the serialized body — so what
    /// the host sees is exactly what leaves. Redaction is applied once,
    /// here, so no caller can forget it.
    #[must_use]
    pub(crate) fn begin(&self, request: &TransportRequest) -> WireTapExchange {
        WireTapExchange::open(self.tap.clone(), request)
    }
}

#[cfg(all(
    not(feature = "wire-tap"),
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
#[cfg_attr(not(feature = "wire-tap"), allow(clippy::unused_self))]
impl WireSlot {
    /// Whether exchanges opened from this slot reach a host: never, with
    /// no tap to reach.
    #[cfg_attr(not(feature = "anthropic"), allow(dead_code))]
    #[must_use]
    pub(crate) fn is_live(&self) -> bool {
        false
    }

    /// Open an exchange that reports nothing.
    ///
    /// The feature-off shape every hook site calls; its argument is the
    /// same so the sites compile identically in both builds.
    #[must_use]
    pub(crate) fn begin(&self, request: &TransportRequest) -> WireTapExchange {
        let _ = request;
        WireTapExchange {}
    }
}

#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
impl WireTapExchange {
    /// An exchange that reaches no host: the handle a site holds when the
    /// client holds no tap but still walks the hook sites.
    ///
    /// Every method on it is a no-op, so the sites compile and read the
    /// same as with a tap.
    #[cfg_attr(not(feature = "bedrock"), allow(dead_code))]
    #[must_use]
    pub(crate) fn detached() -> Self {
        Self { open: None }
    }

    /// Report the response head, with the time since the request left.
    ///
    /// Takes the status and headers as the client holds them, so a probe
    /// holding only parts and a loop holding the response both report.
    pub(crate) fn on_response(&mut self, status: u16, headers: &[Header]) {
        if let Some(open) = &mut self.open {
            let head = WireResponseHead {
                status,
                headers: redacted_headers(headers),
                latency: open.started.elapsed(),
            };
            open.tap.on_response(open.id, head);
        }
    }

    /// Report one frame of the body as it arrived, or a whole body.
    ///
    /// Counts the bytes toward the exchange summary before handing them to
    /// the tap, so the summary and the frames agree.
    pub(crate) fn on_chunk(&mut self, event: &str, data: &[u8]) {
        if let Some(open) = &mut self.open {
            open.bytes_in = open.bytes_in.saturating_add(data.len() as u64);
            open.tap.on_chunk(open.id, WireChunk { event, data });
        }
    }

    /// End the exchange as completed and fire the summary.
    ///
    /// For the site that read to the end it expected; the exchange is
    /// consumed so nothing reports after it.
    pub(crate) fn end_ok(self) {
        self.end(WireOutcome::Succeeded);
    }

    /// End the exchange as failed and hand the error back for the `?` that
    /// reports it, so a fallible call site reports once, in one expression.
    ///
    /// The exchange is consumed, so nothing can report after the error.
    /// A `map_err` at a site that keeps the exchange in hand uses [`report_error`](Self::report_error) instead.
    pub(crate) fn fail(self, error: ApiError) -> ApiError {
        self.end(WireOutcome::Failed);
        error
    }

    /// [`fail`](Self::fail) through a mutable reference, for a `map_err`
    /// at a site that keeps the exchange in hand.
    ///
    /// The exchange ends as failed and is left detached, so nothing after
    /// reports twice, and the binding stays usable after the call — which
    /// is what a loop needs between a fallible read and its end.
    pub(crate) fn report_error(&mut self, error: ApiError) -> ApiError {
        std::mem::take(self).fail(error)
    }

    /// Fire the summary once, however the exchange ended.
    ///
    /// Marks the exchange ended before the callback, so a drop inside the
    /// callback cannot report a second time.
    fn end(mut self, outcome: WireOutcome) {
        if let Some(open) = &mut self.open {
            let summary = WireExchange {
                bytes_out: open.bytes_out,
                bytes_in: open.bytes_in,
                duration: open.started.elapsed(),
                outcome,
            };
            open.ended = true;
            open.tap.on_exchange_end(open.id, summary);
        }
    }

    /// Open an exchange: assign its id, fire the request callback with the
    /// head and body as sent, and start its clock.
    ///
    /// With no tap installed this returns a detached exchange without reading
    /// the request.
    /// A tapless client in a feature-on build pays nothing beyond the id it never reads.
    fn open(tap: Option<Arc<dyn WireTap>>, request: &TransportRequest) -> Self {
        let Some(tap) = tap else {
            return Self { open: None };
        };
        let id =
            WireExchangeId(NEXT_EXCHANGE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        let head = request_head(
            method_name(request.method),
            &request.url,
            &request.headers,
            &request.body,
        );
        tap.on_request(id, head);
        Self {
            open: Some(OpenExchange {
                id,
                tap,
                started: Instant::now(),
                bytes_out: request.body.len() as u64,
                bytes_in: 0,
                ended: false,
            }),
        }
    }
}

#[cfg(all(
    not(feature = "wire-tap"),
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
#[cfg_attr(not(feature = "wire-tap"), allow(clippy::unused_self))]
impl WireTapExchange {
    /// An exchange that reaches no host.
    ///
    /// The handle a site holds before it knows whether a tap is installed,
    /// or when none is; every report on it is a no-op.
    #[cfg_attr(not(feature = "bedrock"), allow(dead_code))]
    #[must_use]
    pub(crate) fn detached() -> Self {
        Self {}
    }

    /// Report the response head: nothing to report.
    ///
    /// The feature-off shape of the response callback.
    /// The feature-off shape of the response callback.
    /// The arguments are kept so the hook sites are one shape of code in both builds.
    pub(crate) fn on_response(&mut self, status: u16, headers: &[Header]) {
        let _ = (status, headers);
    }

    /// Report one frame: nothing to report.
    ///
    /// The feature-off shape of the frame callback.
    /// The feature-off shape of the frame callback.
    /// The arguments are kept so the hook sites are one shape of code in both builds.
    pub(crate) fn on_chunk(&mut self, event: &str, data: &[u8]) {
        let _ = (event, data);
    }

    /// End the exchange as completed.
    ///
    /// The feature-off shape; the exchange is empty and nothing fires.
    /// The feature-off shape; the exchange is empty and nothing fires.
    /// Consumed like the real method, so a site's ownership reads the same in both builds.
    pub(crate) fn end_ok(self) {}
    /// End the exchange as failed and hand the error back unchanged.
    ///
    /// The feature-off shape of `fail`, so a `?` site reads the same.
    /// The feature-off shape of `fail`, so a `?` site reads the same.
    /// The error is handed back untouched, and the exchange was never anything to end.
    pub(crate) fn fail(self, error: ApiError) -> ApiError {
        error
    }

    /// [`fail`](Self::fail) through a mutable reference: the error, unchanged.
    ///
    /// The feature-off shape of `report_error`.
    /// The feature-off shape of `report_error`.
    /// The binding is left as it was, so nothing downstream notices.
    pub(crate) fn report_error(&mut self, error: ApiError) -> ApiError {
        error
    }
}

#[cfg(all(
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
impl Drop for WireTapExchange {
    fn drop(&mut self) {
        if let Some(open) = &mut self.open
            && !open.ended
        {
            open.ended = true;
            if std::thread::panicking() {
                // Unwinding from a tap that panicked in an earlier
                // callback: calling it again from here would be a second
                // panic, and a panic inside drop aborts the process.
                return;
            }
            let summary = WireExchange {
                bytes_out: open.bytes_out,
                bytes_in: open.bytes_in,
                duration: open.started.elapsed(),
                outcome: WireOutcome::Cancelled,
            };
            open.tap.on_exchange_end(open.id, summary);
        }
    }
}

#[cfg(all(
    test,
    feature = "wire-tap",
    any(
        feature = "openai",
        feature = "anthropic",
        feature = "gemini",
        feature = "bedrock"
    )
))]
mod tests {
    #![allow(clippy::missing_panics_doc)]

    use std::sync::Mutex;

    use super::*;

    /// A tap that writes what it saw, in order, into one log.
    #[derive(Default)]
    struct RecordingTap {
        log: Mutex<Vec<String>>,
    }

    impl WireTap for RecordingTap {
        fn on_request(&self, exchange: WireExchangeId, head: WireRequestHead<'_>) {
            let headers: Vec<String> = head
                .headers
                .iter()
                .map(|(name, value)| match value {
                    WireHeader::Redacted => format!("{name}=<redacted>"),
                    WireHeader::Value(bytes) => {
                        format!("{name}={}", String::from_utf8_lossy(bytes))
                    }
                })
                .collect();
            self.log.lock().expect("log lock").push(format!(
                "request {:?} {} {} {:?} {:?}",
                exchange, head.method, head.url, head.body, headers
            ));
        }

        fn on_response(&self, exchange: WireExchangeId, head: WireResponseHead<'_>) {
            self.log
                .lock()
                .expect("log lock")
                .push(format!("response {:?} status={}", exchange, head.status));
        }

        fn on_chunk(&self, exchange: WireExchangeId, chunk: WireChunk<'_>) {
            self.log.lock().expect("log lock").push(format!(
                "chunk {:?} event={:?} data={:?}",
                exchange,
                chunk.event,
                String::from_utf8_lossy(chunk.data)
            ));
        }

        fn on_exchange_end(&self, exchange: WireExchangeId, summary: WireExchange) {
            self.log.lock().expect("log lock").push(format!(
                "end {:?} out={} in={} {:?}",
                exchange, summary.bytes_out, summary.bytes_in, summary.outcome
            ));
        }
    }

    fn slot(tap: &Arc<RecordingTap>) -> WireSlot {
        WireSlot::new(Some(tap.clone()))
    }

    /// A seam request for the request callback: a method, an address, the
    /// headers the client applied, and the body about to leave.
    fn request(
        method: Method,
        url: &str,
        headers: Vec<Header>,
        body: &'static [u8],
    ) -> TransportRequest {
        TransportRequest {
            method,
            url: url.to_string(),
            headers,
            body: body.to_vec(),
            deadline: None,
        }
    }

    #[test]
    fn a_credential_header_arrives_redacted_and_a_content_type_by_value() {
        let tap = Arc::new(RecordingTap::default());
        let headers = vec![
            Header::new("authorization", "Bearer sk-secret"),
            Header::new("x-api-key", "sk-ant-secret"),
            Header::new("api-key", "gemini-secret"),
            Header::new("cookie", "session=secret"),
            Header::new("proxy-authorization", "Basic secret"),
            Header::new("content-type", "application/json"),
        ];
        let _exchange =
            slot(&tap).begin(&request(Method::Post, "https://x.test/v1", headers, b"{}"));
        let log = tap.log.lock().expect("log lock");
        let request = &log[0];
        assert!(request.contains("authorization=<redacted>"), "{request}");
        assert!(request.contains("x-api-key=<redacted>"), "{request}");
        assert!(
            request.contains("\"api-key=<redacted>\""),
            "the bare api-key header is redacted on its own, not as x-api-key's tail: {request}"
        );
        assert!(request.contains("cookie=<redacted>"), "{request}");
        assert!(
            request.contains("proxy-authorization=<redacted>"),
            "{request}"
        );
        assert!(
            request.contains("content-type=application/json"),
            "a content type is not a credential: {request}"
        );
    }

    #[test]
    fn a_sensitive_header_value_arrives_redacted_whatever_its_name() {
        let tap = Arc::new(RecordingTap::default());
        let headers = vec![Header::sensitive("x-custom", "secret")];
        let _exchange = slot(&tap).begin(&request(Method::Post, "https://x.test", headers, b""));
        let log = tap.log.lock().expect("log lock");
        assert!(
            log[0].contains("x-custom=<redacted>"),
            "a value the client marked sensitive never reaches the host: {}",
            log[0]
        );
    }

    #[test]
    fn a_key_like_query_value_arrives_redacted_with_its_name_kept() {
        let tap = Arc::new(RecordingTap::default());
        let url = "https://x.test/v1/models?model=gpt-x&key=sk-secret&api_key=k2&apikey=k3&token=t&access_token=a&sig=s&limit=5";
        let _exchange = slot(&tap).begin(&request(Method::Get, url, Vec::new(), b""));
        let log = tap.log.lock().expect("log lock");
        let request = &log[0];
        assert!(request.contains("model=gpt-x"), "{request}");
        assert!(request.contains("limit=5"), "{request}");
        for (name, secret) in [
            ("key", "sk-secret"),
            ("api_key", "k2"),
            ("apikey", "k3"),
            ("token", "t"),
            ("access_token", "a"),
            ("sig", "s"),
        ] {
            assert!(
                request.contains(&format!("{name}={REDACTED_QUERY_VALUE}")),
                "{name} keeps its name and loses its value: {request}"
            );
            assert!(!request.contains(&format!("{name}={secret}")), "{request}");
        }
    }

    #[test]
    fn a_url_without_key_like_parameters_is_borrowed_unchanged() {
        let url = "https://x.test/v1/chat?model=gpt-x&stream=true";
        assert!(matches!(redacted_url(url), Cow::Borrowed(_)));
        assert!(matches!(
            redacted_url("https://x.test/v1/chat"),
            Cow::Borrowed(_)
        ));
        assert!(matches!(
            redacted_url("https://x.test/v1/chat?model=x&key="),
            Cow::Owned(_)
        ));
    }

    #[test]
    fn a_control_character_inside_a_credential_name_reads_as_sent() {
        assert_eq!(
            redacted_url("https://x.test/v1?ke\ny=sk-secret"),
            format!("https://x.test/v1?key={REDACTED_QUERY_VALUE}"),
            "a line feed the configured string carried inside the name is not on the wire"
        );
        assert_eq!(
            redacted_url("https://x.test/v1?to\tken=sk-secret&model=m"),
            format!("https://x.test/v1?token={REDACTED_QUERY_VALUE}&model=m"),
            "and neither is a tab"
        );
        assert_eq!(
            redacted_url("https://x.test/v\t1?model=m"),
            "https://x.test/v1?model=m",
            "the parser discards them everywhere, so the report does too"
        );
        assert!(
            matches!(redacted_url("https://x.test/v1?model=m"), Cow::Borrowed(_)),
            "a clean URL is still borrowed as is"
        );
    }

    #[test]
    fn a_url_loses_its_userinfo_and_reads_encoded_credential_names() {
        assert_eq!(
            redacted_url("https://user:pass@x.test/v1/models?model=m"),
            "https://x.test/v1/models?model=m"
        );
        assert_eq!(
            redacted_url("https://x.test/v1/models?api%5Fkey=secret&model=m"),
            "https://x.test/v1/models?api%5Fkey=[REDACTED]&model=m"
        );
        assert_eq!(redacted_url("https://user@x.test/v1"), "https://x.test/v1");
        assert_eq!(
            redacted_url("https:////user:pass@x.test/v1?model=m"),
            "https://x.test/v1?model=m",
            "extra slashes before the authority hide nothing from the transport's parser"
        );
        assert_eq!(
            redacted_url("https:\\\\user:pass@x.test\\v1"),
            "https://x.test/v1",
            "and neither do backslashes, which the parser reads as slashes"
        );
        assert_eq!(
            redacted_url("not a url"),
            "[not a url]",
            "a URL the parser refuses is never echoed back"
        );
        assert_eq!(
            redacted_url("https://x.test/v1?to%6ben=x"),
            "https://x.test/v1?to%6ben=[REDACTED]"
        );
    }

    /// A tap that panics from its first chunk callback and counts its ends.
    struct PanickingTap {
        ends: std::sync::atomic::AtomicUsize,
    }

    impl WireTap for PanickingTap {
        fn on_request(&self, _exchange: WireExchangeId, _head: WireRequestHead<'_>) {}
        fn on_response(&self, _exchange: WireExchangeId, _head: WireResponseHead<'_>) {}
        fn on_chunk(&self, _exchange: WireExchangeId, _chunk: WireChunk<'_>) {
            panic!("the tap panicked on a chunk");
        }
        fn on_exchange_end(&self, _exchange: WireExchangeId, _summary: WireExchange) {
            self.ends.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn a_drop_during_a_panic_does_not_call_the_tap_again() {
        let tap = Arc::new(PanickingTap {
            ends: std::sync::atomic::AtomicUsize::new(0),
        });
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut exchange = WireSlot::new(Some(tap.clone())).begin(&request(
                Method::Get,
                "https://x.test",
                Vec::new(),
                b"",
            ));
            exchange.on_chunk("", b"frame");
        }));
        assert!(result.is_err(), "the tap's own panic propagates");
        assert_eq!(
            tap.ends.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "the summary callback is not fired from a drop that happens while unwinding"
        );
    }

    #[test]
    fn a_live_exchange_fires_the_four_callbacks_in_order_under_one_id() {
        let tap = Arc::new(RecordingTap::default());
        let mut exchange = slot(&tap).begin(&request(
            Method::Post,
            "https://x.test",
            Vec::new(),
            br#"{"a":1}"#,
        ));
        exchange.on_response(200, &[Header::new("content-type", "text/event-stream")]);
        exchange.on_chunk("message_start", b"event: message_start\ndata: {}\n");
        exchange.on_chunk("message_stop", b"data: [done]\n");
        exchange.end_ok();
        let log = tap.log.lock().expect("log lock");
        let shapes: Vec<&str> = log
            .iter()
            .map(|entry| entry.split(' ').next().unwrap_or(""))
            .collect();
        assert_eq!(shapes, vec!["request", "response", "chunk", "chunk", "end"]);
        let ids: Vec<String> = log
            .iter()
            .map(|entry| entry.split(' ').nth(1).unwrap_or("").to_string())
            .collect();
        assert!(
            ids.windows(2).all(|pair| pair[0] == pair[1]),
            "every callback of one exchange carries the same id: {log:?}"
        );
        assert!(log[4].contains("out=7"), "{}", log[4]);
        assert!(log[4].contains("in=43"), "{}", log[4]);
        assert!(log[4].contains("Succeeded"), "{}", log[4]);
        drop(log);
    }

    #[test]
    fn an_exchange_dropped_without_an_end_reports_cancelled() {
        let tap = Arc::new(RecordingTap::default());
        {
            let _exchange =
                slot(&tap).begin(&request(Method::Get, "https://x.test", Vec::new(), b""));
        }
        let log = tap.log.lock().expect("log lock");
        assert_eq!(log.len(), 2, "{log:?}");
        assert!(log[1].contains("Cancelled"), "{}", log[1]);
    }

    #[test]
    fn fail_ends_the_exchange_as_failed_and_hands_the_error_back() {
        let tap = Arc::new(RecordingTap::default());
        let exchange = slot(&tap).begin(&request(Method::Get, "https://x.test", Vec::new(), b""));
        let error = exchange.fail(ApiError::http("boom"));
        assert!(error.to_string().contains("boom"), "{}", error);
        let log = tap.log.lock().expect("log lock");
        assert!(log[1].contains("Failed"), "{}", log[1]);
    }

    #[test]
    fn a_slot_without_a_tap_opens_nothing() {
        let slot = WireSlot::default();
        assert!(!slot.is_live());
        let mut exchange = slot.begin(&request(Method::Get, "https://x.test", Vec::new(), b""));
        exchange.on_response(204, &[]);
        exchange.on_chunk("", b"ignored");
        exchange.end_ok();
    }

    #[test]
    fn two_exchanges_never_share_an_id() {
        let tap = Arc::new(RecordingTap::default());
        let _first = slot(&tap).begin(&request(Method::Get, "https://x.test/a", Vec::new(), b""));
        let _second = slot(&tap).begin(&request(Method::Get, "https://x.test/b", Vec::new(), b""));
        let log = tap.log.lock().expect("log lock");
        let first = log[0].split(' ').nth(1).unwrap_or("").to_string();
        let second = log[1].split(' ').nth(1).unwrap_or("").to_string();
        assert_ne!(first, second, "{log:?}");
    }
}
