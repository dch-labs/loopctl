//! The transport seam: one request and response vocabulary and the
//! [`HttpTransport`] trait a provider client sends through.
//!
//! A transport owns the wire and nothing else. It takes a
//! [`TransportRequest`] — a method, a URL, string-typed headers, an
//! encoded body, and an optional per-request deadline — and answers a
//! [`TransportResponse`] whose body is a [`BodyStream`] of byte chunks.
//! No HTTP client is named here on purpose: whatever carries the bytes
//! — an HTTP client, a cassette replayer, a websocket, a test double —
//! implements the same trait, so the carrier can be swapped without
//! touching a client. Status classification stays with the caller — a
//! transport reports only a failure to reach or read the wire, as
//! [`ApiError::http`].
//!
//! Headers are plain strings so a recording survives any client's header
//! type, and one built with [`Header::sensitive`] never prints its value
//! through `Debug`. Nothing here is feature-gated and nothing here needs
//! a dependency beyond `serde`, `serde_json`, and `futures`.
//!
//! # Quick Start
//!
//! A test double that answers every request with `200` and the request's
//! own URL as the body, driven the way a provider client drives it:
//!
//! ```
//! use futures::StreamExt;
//! use loopctl::api::error::ApiError;
//! use loopctl::transport::{
//!     BoxSendFuture, HttpTransport, TransportRequest, TransportResponse,
//! };
//!
//! /// Answers each request with its own URL as the body.
//! #[derive(Debug)]
//! struct EchoUrl;
//!
//! impl HttpTransport for EchoUrl {
//!     fn send(
//!         &self,
//!         request: TransportRequest,
//!     ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
//!         Box::pin(async move {
//!             let body = request.url.into_bytes();
//!             Ok(TransportResponse::from_bytes(200, Vec::new(), body))
//!         })
//!     }
//!
//!     fn name(&self) -> &'static str {
//!         "echo-url"
//!     }
//! }
//!
//! # async fn example() {
//! let transport = EchoUrl;
//! let request = TransportRequest::get("https://example.test/v1/models", Vec::new());
//! let response = transport
//!     .send(request)
//!     .await
//!     .expect("the double always answers");
//! assert!(response.is_success());
//! let body: Vec<u8> = response
//!     .body
//!     .map(|chunk| chunk.expect("the body reads"))
//!     .concat()
//!     .await;
//! assert_eq!(body, b"https://example.test/v1/models");
//! # }
//! # fn main() {
//! #     tokio::runtime::Runtime::new().unwrap().block_on(example());
//! # }
//! ```
//!
//! [`ApiError::http`]: crate::api::error::ApiError::http

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::api::error::ApiError;

/// One piece of a response body: the bytes of a single read.
///
/// A stream yields chunks in the order the wire delivered them and in
/// the size the transport read them; concatenated in order, they are the
/// whole body. Owned bytes and nothing else, so no transport's buffer
/// type leaks into the seam.
pub type Chunk = Vec<u8>;

/// The body of a [`TransportResponse`], yielded chunk by chunk.
///
/// The stream is pinned, boxed, and `Send`, so a response moves between
/// tasks and is held behind a trait object; the items arrive until the
/// body ends, and the one that fails carries the read failure as
/// [`ApiError`].
pub type BodyStream = Pin<Box<dyn Stream<Item = Result<Chunk, ApiError>> + Send>>;

/// A boxed, `Send` future — the return shape that keeps [`HttpTransport`]
/// object-safe.
///
/// A trait method cannot return `impl Future`, and `dyn` dispatch needs
/// one concrete type, so [`HttpTransport::send`] returns this alias. The
/// future owns everything it needs: it borrows nothing, so it is
/// `'static` and can be awaited on any task.
pub type BoxSendFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;

/// The method of a [`TransportRequest`].
///
/// Only the two a provider exchange needs: a model request is a `POST`
/// carrying a JSON body, and a metadata route (listing models, pinging
/// an endpoint) is a `GET` carrying none. Serializes as the upper-case
/// verb — `"GET"`, `"POST"` — so a recording reads like the request line
/// it replays.
///
/// # Example
///
/// ```
/// use loopctl::transport::Method;
///
/// assert_eq!(serde_json::to_string(&Method::Post).unwrap(), r#""POST""#);
/// assert_eq!(serde_json::from_str::<Method>(r#""GET""#).unwrap(), Method::Get);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Method {
    /// Retrieves a resource; a request built for it carries no body.
    ///
    /// The metadata routes use it, and [`TransportRequest::get`] builds
    /// one with no body.
    Get,

    /// Submits a resource; the request carries the body.
    ///
    /// A model request is a `POST`, and [`TransportRequest::post_json`]
    /// builds its usual shape.
    Post,
}

/// One HTTP header, held as two strings and a flag.
///
/// [`new`](Self::new) lower-cases the name, so two spellings of one
/// header are equal, and [`sensitive`](Self::sensitive) marks a
/// credential: its value never prints through `Debug`, and the mark is
/// what a recorder scrubs by before writing a cassette. Neither string
/// is validated here — a transport is where a name or a value the wire
/// cannot carry fails the send. The value is stored exactly as given,
/// so the bytes a host set are the bytes that leave.
///
/// # Example
///
/// ```
/// use loopctl::transport::Header;
///
/// let accept = Header::new("Accept", "application/json");
/// assert_eq!(accept.name, "accept");
/// assert_eq!(accept.value, "application/json");
/// assert!(!accept.sensitive);
/// ```
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Header {
    /// The header name, lower-cased.
    ///
    /// Both constructors fold it, so [`Header::new`] and
    /// [`Header::sensitive`] store the same name however the caller
    /// spelled it; a lookup through [`TransportRequest::header`] still
    /// compares without case, since a struct literal may store any.
    pub name: String,

    /// The header value, exactly as given.
    ///
    /// No trimming and no re-encoding happen here: the bytes a host set
    /// are the bytes that leave, whatever they spell — a token, a date,
    /// a media type.
    pub value: String,

    /// Whether the value is a credential.
    ///
    /// `true` for a header built with [`Header::sensitive`]; `Debug`
    /// then prints `[REDACTED]` in the value's place, and the wire tap
    /// reports the value as redacted. A cassette recording (the `cassette`
    /// feature) drops a marked header whole, on the request and the response
    /// side alike, whatever its name — the mark outranks the name-based
    /// scrub. Deserializes to `false` when absent, so a recording written
    /// before the flag existed reads as plain.
    #[serde(default)]
    pub sensitive: bool,
}

impl fmt::Debug for Header {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("Header");
        debug.field("name", &self.name);
        if self.sensitive {
            debug.field("value", &"[REDACTED]");
        } else {
            debug.field("value", &self.value);
        }
        debug.field("sensitive", &self.sensitive).finish()
    }
}

impl Header {
    /// Builds a plain header: the name lower-cased, the value verbatim.
    ///
    /// The name is stored lower-cased so two spellings of one header are
    /// equal and serialize alike; a credential should be built with
    /// [`sensitive`](Self::sensitive) instead, so its value stays out of
    /// logs and recordings.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::transport::Header;
    ///
    /// let version = Header::new("Anthropic-Version", "2023-06-01");
    /// assert_eq!(version.name, "anthropic-version");
    /// assert_eq!(version.value, "2023-06-01");
    /// ```
    #[must_use]
    pub fn new(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self::build(name, value, false)
    }

    /// Builds a credential header: as [`new`](Self::new), and marked
    /// sensitive.
    ///
    /// The mark is the one thing recorders and `Debug` consult: a value
    /// is never judged by its content here, so a host names every secret
    /// it sends — an API key, a bearer token, a signed query parameter.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::transport::Header;
    ///
    /// let key = Header::sensitive("X-Api-Key", "sk-live-0001");
    /// assert!(key.sensitive);
    /// assert_eq!(format!("{key:?}").contains("sk-live-0001"), false);
    /// ```
    #[must_use]
    pub fn sensitive(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self::build(name, value, true)
    }

    /// The shared constructor behind [`Header::new`] and
    /// [`Header::sensitive`]: lower-case the name, keep the value.
    fn build(name: impl Into<String>, value: impl Into<String>, sensitive: bool) -> Self {
        Self {
            name: name.into().to_ascii_lowercase(),
            value: value.into(),
            sensitive,
        }
    }
}

/// One outbound request, described in terms any transport can carry.
///
/// A method, a URL, string-typed headers, an already-encoded body, and
/// the one timing knob a request owns: a per-request deadline. Build one with
/// [`post_json`](Self::post_json) or [`get`](Self::get); a struct
/// literal serves anything else a wire needs — a signed request, a body
/// that is not JSON. It clones and compares, for a recorder that keeps a
/// copy and a test that checks one.
///
/// # No `Debug`
///
/// The request has none on purpose. Its URL can carry a credential — a
/// key-like query value, a `user:password@` authority — and its body is
/// the prompt itself, so a derived `Debug` would put secrets and
/// conversation content into logs; log the method, a status, or one
/// header by name instead.
#[derive(Clone, PartialEq, Eq)]
pub struct TransportRequest {
    /// The request method.
    ///
    /// [`Method::Post`] for a model request, [`Method::Get`] for a
    /// metadata route; the constructors set it, and a struct literal
    /// names it.
    pub method: Method,

    /// The absolute URL the request is sent to.
    ///
    /// The transport parses it as given — scheme, authority, path, and
    /// query travel verbatim — so a signed or parameterised URL needs no
    /// second form.
    pub url: String,

    /// The request headers, in send order.
    ///
    /// The order is the one the transport applies them in; a lookup
    /// through [`header`](Self::header) is case-insensitive and answers
    /// the first match.
    pub headers: Vec<Header>,

    /// The request body, already encoded, as raw bytes.
    ///
    /// Nothing in the seam inspects it. [`post_json`](Self::post_json)
    /// serializes its JSON value exactly once, into these bytes, and a
    /// struct literal supplies any other encoding.
    pub body: Vec<u8>,

    /// A deadline on the whole request, as a duration.
    ///
    /// The transport enforces it as the request's own bound — the reqwest
    /// carrier as the request's total timeout, from the send through the
    /// end of the body, on top of the client's own settings — so a probe
    /// can hold one exchange to seconds while the client keeps a
    /// conversational read timeout. `None` leaves the transport's own
    /// configuration in charge, and both constructors leave it unset.
    ///
    /// It is for a bounded exchange — a probe, a listing — and a generation
    /// leaves it unset: the carrier's read timeout bounds a silent socket,
    /// the stream handler owns the turn's budget, and a deadline here cuts
    /// a healthy long stream at the same mark on every retry. A failure
    /// this deadline cuts answers
    /// [`is_timeout`](crate::api::error::ApiError::is_timeout) with `true`,
    /// in the send and while the body streams alike; a client read or
    /// connect timeout that fires first is not this deadline and stays a
    /// plain transport failure, so the retry ladder and the non-streaming
    /// fallback still apply to it.
    pub deadline: Option<Duration>,
}

impl TransportRequest {
    /// Builds a `POST` carrying a JSON body.
    ///
    /// The body is serialized to bytes once, here, so the bytes in the
    /// request are the bytes that leave. A `content-type:
    /// application/json` header is appended after the caller's headers
    /// unless the caller already named a content type, in whatever
    /// case, so a request never carries two; the headers are kept in
    /// the order given.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::Json`] when the value cannot be serialized.
    /// A `serde_json::Value` always can, so the error arm exists for the
    /// signature's honesty rather than an expected failure.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::transport::{Method, TransportRequest};
    ///
    /// let request = TransportRequest::post_json(
    ///     "https://example.test/v1/messages",
    ///     Vec::new(),
    ///     &serde_json::json!({ "model": "llm-1" }),
    /// )
    /// .unwrap();
    /// assert_eq!(request.method, Method::Post);
    /// assert_eq!(request.header("Content-Type"), Some("application/json"));
    /// assert_eq!(request.body, br#"{"model":"llm-1"}"#);
    /// ```
    pub fn post_json(
        url: impl Into<String>,
        headers: Vec<Header>,
        body: &serde_json::Value,
    ) -> Result<Self, ApiError> {
        let body = serde_json::to_vec(body)?;
        let mut headers = headers;
        if find_header(&headers, "content-type").is_none() {
            headers.push(Header::new("content-type", "application/json"));
        }
        Ok(Self {
            method: Method::Post,
            url: url.into(),
            headers,
            body,
            deadline: None,
        })
    }

    /// Builds a `GET` with no body, for the metadata routes.
    ///
    /// The headers are kept in the order given and no content type is
    /// applied, since there is no content to describe; the deadline
    /// starts unset.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::transport::{Header, Method, TransportRequest};
    ///
    /// let request = TransportRequest::get(
    ///     "https://example.test/v1/models",
    ///     vec![Header::sensitive("Authorization", "Bearer token")],
    /// );
    /// assert_eq!(request.method, Method::Get);
    /// assert!(request.body.is_empty());
    /// assert_eq!(request.headers.len(), 1);
    /// ```
    #[must_use]
    pub fn get(url: impl Into<String>, headers: Vec<Header>) -> Self {
        Self {
            method: Method::Get,
            url: url.into(),
            headers,
            body: Vec::new(),
            deadline: None,
        }
    }

    /// Looks up a request header by name, without regard to case.
    ///
    /// Both spellings are folded — the stored name and the one asked for
    /// — so a header is found however either was spelled, and the first
    /// match in send order is the answer.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::transport::{Header, TransportRequest};
    ///
    /// let request = TransportRequest::get(
    ///     "https://example.test/v1/models",
    ///     vec![Header::new("X-Goog-Api-Key", "key")],
    /// );
    /// assert_eq!(request.header("x-goog-api-key"), Some("key"));
    /// assert_eq!(request.header("X-REQUEST-ID"), None);
    /// ```
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        find_header(&self.headers, name)
    }
}

/// One answered request: a status, the response headers, and the body as
/// a stream.
///
/// The body is not buffered — a provider stream should yield its chunks
/// as the wire delivers them — so a consumer that wants the whole body
/// collects [`body`](Self::body) itself. [`from_bytes`](Self::from_bytes)
/// builds one when the body is already in hand.
///
/// # Example
///
/// ```
/// use futures::StreamExt;
/// use loopctl::transport::TransportResponse;
///
/// # async fn example() {
/// let response = TransportResponse::from_bytes(200, Vec::new(), b"{}".to_vec());
/// let body: Vec<u8> = response.body.map(|chunk| chunk.unwrap()).concat().await;
/// assert_eq!(body, b"{}");
/// # }
/// # fn main() {
/// #     tokio::runtime::Runtime::new().unwrap().block_on(example());
/// # }
/// ```
pub struct TransportResponse {
    /// The HTTP status code the server answered with, as a plain number.
    ///
    /// Unclassified: [`is_success`](Self::is_success) reads the `2xx`
    /// range, and every other mapping — a `429` to a rate limit — is the
    /// caller's.
    pub status: u16,

    /// The response headers, in the order the carrier lists them.
    ///
    /// The order is the carrier's, not the wire's: a carrier that reads
    /// its headers off a header map lists a name's values together,
    /// wherever each sat on the wire, so the wire's own sequence cannot be
    /// read back from here. A lookup through [`header`](Self::header) is
    /// case-insensitive and answers the first match.
    pub headers: Vec<Header>,

    /// The response body, yielded in the chunks the wire delivered.
    ///
    /// A stream rather than a buffer, so a provider's tokens reach the
    /// caller as they arrive; [`content_length`](Self::content_length)
    /// declares its size when the server did.
    pub body: BodyStream,
}

impl TransportResponse {
    /// Whether the status is in the `2xx` range (`200..300`).
    ///
    /// The one classification a response offers: every other status is
    /// the caller's to map — a `429` to a rate limit, a `401` to an
    /// authentication failure — because only the caller knows the
    /// provider's status table.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::transport::TransportResponse;
    ///
    /// let response = TransportResponse::from_bytes(204, Vec::new(), Vec::new());
    /// assert!(response.is_success());
    /// ```
    #[must_use]
    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }

    /// Looks up a response header by name, without regard to case.
    ///
    /// A server spells `Content-Type` however it likes; the lookup reads
    /// it the same either way and answers the first match in the list's
    /// order.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::transport::{Header, TransportResponse};
    ///
    /// let headers = vec![Header::new("Retry-After", "3")];
    /// let response = TransportResponse::from_bytes(429, headers, Vec::new());
    /// assert_eq!(response.header("retry-after"), Some("3"));
    /// ```
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        find_header(&self.headers, name)
    }

    /// The declared body length from `Content-Length`, in bytes.
    ///
    /// The grammar is digits and nothing else; whitespace around the
    /// number is tolerated, and anything else — a sign, a word, the
    /// list form `12, 13` — answers `None`, because a malformed
    /// declaration is missing information, never a figure to guess at.
    /// The header's absence answers `None` too.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::transport::{Header, TransportResponse};
    ///
    /// let headers = vec![Header::new("Content-Length", " 12 ")];
    /// let response = TransportResponse::from_bytes(200, headers, Vec::new());
    /// assert_eq!(response.content_length(), Some(12));
    /// ```
    #[must_use]
    pub fn content_length(&self) -> Option<u64> {
        self.header("content-length").and_then(parse_content_length)
    }

    /// Builds a response whose body is `body`, yielded as one chunk.
    ///
    /// The status and the headers are kept as given. An empty body
    /// yields no chunk at all, so a consumer collecting the stream sees
    /// the same zero bytes it would from any empty body.
    ///
    /// # Example
    ///
    /// ```
    /// use futures::StreamExt;
    /// use loopctl::transport::{Chunk, Header, TransportResponse};
    ///
    /// # async fn example() {
    /// let headers = vec![Header::new("Content-Type", "application/json")];
    /// let response = TransportResponse::from_bytes(200, headers, b"{\"ok\":true}".to_vec());
    /// let chunks: Vec<Chunk> = response.body.map(|chunk| chunk.unwrap()).collect().await;
    /// assert_eq!(chunks, vec![b"{\"ok\":true}".to_vec()]);
    /// # }
    /// # fn main() {
    /// #     tokio::runtime::Runtime::new().unwrap().block_on(example());
    /// # }
    /// ```
    #[must_use]
    pub fn from_bytes(status: u16, headers: Vec<Header>, body: Vec<u8>) -> Self {
        let chunks = if body.is_empty() {
            Vec::new()
        } else {
            vec![Ok(body)]
        };
        Self {
            status,
            headers,
            body: Box::pin(futures::stream::iter(chunks)),
        }
    }
}

/// The seam a provider client sends through, whatever carries the bytes.
///
/// An implementation owns the wire — an HTTP client, a cassette
/// replayer, a websocket, a test double — and a client holds the trait
/// rather than any of them. It is object-safe: the trait object is held
/// as `Arc<dyn HttpTransport>`, so which carrier serves a request is a
/// runtime decision.
///
/// # Example
///
/// A double that echoes the request body back, held as a trait object:
///
/// ```
/// use std::sync::Arc;
/// use loopctl::api::error::ApiError;
/// use loopctl::transport::{
///     BoxSendFuture, HttpTransport, TransportRequest, TransportResponse,
/// };
///
/// /// Answers each request with its own body.
/// #[derive(Debug)]
/// struct EchoBody;
///
/// impl HttpTransport for EchoBody {
///     fn send(
///         &self,
///         request: TransportRequest,
///     ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
///         Box::pin(async move {
///             let body = request.body;
///             Ok(TransportResponse::from_bytes(200, Vec::new(), body))
///         })
///     }
///
///     fn name(&self) -> &'static str {
///         "echo-body"
///     }
/// }
///
/// # async fn example() {
/// use futures::StreamExt;
/// let transport: Arc<dyn HttpTransport> = Arc::new(EchoBody);
/// assert_eq!(transport.name(), "echo-body");
/// let body = serde_json::json!({ "a": 1 });
/// let request = TransportRequest::post_json("https://example.test", Vec::new(), &body).unwrap();
/// let response = transport.send(request).await.unwrap();
/// let echoed: Vec<u8> = response.body.map(|chunk| chunk.unwrap()).concat().await;
/// assert_eq!(echoed, serde_json::to_vec(&body).unwrap());
/// # }
/// # fn main() {
/// #     tokio::runtime::Runtime::new().unwrap().block_on(example());
/// # }
/// ```
pub trait HttpTransport: fmt::Debug + Send + Sync {
    /// Sends one request and answers with the server's response.
    ///
    /// The returned future is boxed, `Send`, and `'static`: it borrows
    /// nothing, so an implementation copies what it needs from `self` —
    /// an `Arc` to its client, a setting — before building it. The
    /// transport does not classify the status: a `4xx` or `5xx` answer is
    /// a successful send whose [`status`](TransportResponse::status) the
    /// caller reads.
    ///
    /// # Errors
    ///
    /// Only transport-level failures — the connection never opened, the
    /// request's deadline elapsed, the body could not
    /// be read, a header the wire cannot carry — as [`ApiError::http`].
    /// An answered request never fails here, whatever its status.
    ///
    /// [`ApiError::http`]: crate::api::error::ApiError::http
    fn send(&self, request: TransportRequest)
    -> BoxSendFuture<Result<TransportResponse, ApiError>>;

    /// The transport's name, for logs and diagnostics.
    ///
    /// A stable, human-readable identifier — `"cassette"`,
    /// `"test-double"` — that says which implementation carried an
    /// exchange; it is reported, never parsed.
    #[must_use]
    fn name(&self) -> &'static str;
}

/// The first header in `headers` whose name equals `name` without regard
/// to case, as its value.
///
/// Shared by [`TransportRequest::header`] and
/// [`TransportResponse::header`]. A header stored by a struct literal
/// may carry any case, so the comparison folds both sides rather than
/// trusting the constructors' lower-casing.
fn find_header<'a>(headers: &'a [Header], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|header| header.name.eq_ignore_ascii_case(name))
        .map(|header| header.value.as_str())
}

/// The length a `Content-Length` value declares, or `None`.
///
/// The field's grammar is `1*DIGIT`: once trimmed, the value is digits
/// and nothing else — a signed `+12` is as malformed as a word, and a
/// figure too large for `u64` fits nowhere either.
fn parse_content_length(value: &str) -> Option<u64> {
    let digits = value.trim();
    if !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u64>().ok()
}

#[cfg(test)]
mod tests;
