//! The transport seam's reqwest carrier.
//!
//! [`ReqwestTransport`] wraps a `reqwest::Client` in the crate's
//! [`HttpTransport`] trait, so a provider client sends through the seam
//! exactly as it did before the seam existed: the client's own pool,
//! timeouts, and TLS settings stay authoritative, each request's headers
//! ride as the client built them — a credential keeps its sensitive mark,
//! which keeps it out of debug output and out of HTTP/2's header
//! compression table — and a request that names a deadline gets it as
//! the request's total timeout. Every failure to reach the wire is
//! the carrier's own to report: the `network` failure telemetry is logged
//! here, once per failure, whichever client sent through it. The module
//! needs only the `providers` feature — a host can hold the carrier
//! before any client is compiled.
//!
//! `split_response` is the other half: a `reqwest::Response` becomes a
//! [`TransportResponse`] — the status, string-typed headers, and a body
//! stream of raw chunks — without buffering the body.

use futures::StreamExt;
use std::time::{Duration, Instant};

use crate::api::error::{ApiError, TIMED_OUT_PREFIX};
use crate::transport::{
    BoxSendFuture, Header, HttpTransport, Method, TransportRequest, TransportResponse,
};

/// An [`HttpTransport`] carried by a `reqwest::Client`.
///
/// The client is held as the host built it: its connection pool, connect
/// and read timeouts, and TLS configuration govern every request sent
/// through the carrier, and nothing here reconfigures it. A builder's
/// `with_http_client` is the host-facing spelling of wrapping a client in
/// this type; `with_transport` installs any carrier the same way.
#[derive(Debug, Clone)]
pub struct ReqwestTransport {
    /// The pooled client every request is sent through.
    client: reqwest::Client,
}

impl ReqwestTransport {
    /// Wraps a pre-built `reqwest::Client` as the seam's carrier.
    ///
    /// The client's configuration is what every request then uses, so a
    /// host that already holds one shares its pool with every provider
    /// built from it; configure timeouts and TLS on that client, not
    /// here. The carrier clones cheaply, since the client itself is a
    /// shared handle.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::provider::transport::ReqwestTransport;
    /// use loopctl::transport::HttpTransport;
    ///
    /// let transport = ReqwestTransport::new(reqwest::Client::new());
    /// assert_eq!(transport.name(), "reqwest");
    /// ```
    #[must_use]
    pub fn new(client: reqwest::Client) -> Self {
        Self { client }
    }
}

impl HttpTransport for ReqwestTransport {
    fn send(
        &self,
        request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        let builder = request_builder(&self.client, &request);
        Box::pin(async move {
            let started = Instant::now();
            let deadline = request.deadline;
            let response = builder.body(request.body).send().await.map_err(|error| {
                let failure = transport_failure(&error, deadline, started);
                log_transport_failure(&failure.to_string());
                failure
            })?;
            Ok(split_response(response, deadline, started))
        })
    }

    fn name(&self) -> &'static str {
        "reqwest"
    }
}

/// The `reqwest` builder for one seam request, everything but the body.
///
/// The method and URL address the request, every header is applied in
/// send order through [`apply_header`], and a request that names a
/// deadline ([`deadline`](TransportRequest::deadline)) gets it as
/// its total timeout, on top of the client's own settings; a request that
/// names none leaves the client's configuration alone. The
/// body is left to the caller, since it moves into the request last.
fn request_builder(
    client: &reqwest::Client,
    request: &TransportRequest,
) -> reqwest::RequestBuilder {
    let builder = match request.method {
        Method::Get => client.get(&request.url),
        Method::Post => client.post(&request.url),
    };
    let builder = request.headers.iter().fold(builder, apply_header);
    match request.deadline {
        Some(deadline) => builder.timeout(deadline),
        None => builder,
    }
}

/// One seam header as `reqwest` applies it, its sensitive mark kept.
///
/// A value marked sensitive is marked the same way on the wire value, so
/// it is never indexed into HTTP/2's header-compression table and never
/// printed by a debug formatter that honours the mark. A value the wire
/// cannot carry — a control character, a non-ASCII byte in a credential —
/// is handed to the builder as written, so the send fails with `reqwest`'s
/// own diagnosis instead of a silent substitution; the message names no
/// value.
fn apply_header(builder: reqwest::RequestBuilder, header: &Header) -> reqwest::RequestBuilder {
    if header.sensitive
        && let Ok(mut value) = reqwest::header::HeaderValue::from_str(&header.value)
    {
        value.set_sensitive(true);
        return builder.header(header.name.as_str(), value);
    }
    builder.header(header.name.as_str(), header.value.as_str())
}

/// The carrier's failure as the plain text the wire produced.
///
/// The error enum's `Display` prefixes every variant (`HTTP error: …`),
/// and the messages a client builds around a transport failure — a
/// probe's kind label, a bounded read's "could not be read" — want the
/// carrier's own words alone, exactly as they read before the seam. Any
/// other error a custom transport returns keeps its full `Display`.
#[cfg_attr(
    any(not(feature = "openai"), not(feature = "bedrock")),
    allow(dead_code)
)]
pub(super) fn failure_text(error: &ApiError) -> String {
    match error {
        ApiError::Http(message, _) => message.clone(),
        _ => error.to_string(),
    }
}

/// One forensic line and one `class=network` counter event per failure
/// to reach the wire (no response, so no id).
///
/// The `network` class of the failure taxonomy, and the carrier's to
/// report: there is no status line and no header to carry, only the
/// transport's own message. `DEBUG` — a connect failure is usually
/// transient and the retry narrates it at the caller's level.
fn log_transport_failure(error: &str) {
    tracing::debug!(
        target: "loopctl::metrics",
        metric = "loopctl.provider.wire_failures",
        class = "network",
        "one provider transport failure"
    );
    tracing::debug!(
        target: "loopctl::provider::forensics",
        class = "network",
        error,
        "provider transport failure"
    );
}

/// Slack allowed when comparing the request's span against its deadline.
///
/// A timer may wake a hair before the wall clock reaches the instant it was
/// armed for; a timeout that fired is still the request's own deadline
/// within a few milliseconds of its span.
const DEADLINE_SLACK: Duration = Duration::from_millis(5);

/// Whether a carrier timeout is the request's own deadline elapsing.
///
/// `reqwest::Error::is_timeout` answers `true` for the client's read and
/// connect timeouts as well as for the request's total timeout, so the
/// predicate alone cannot tell the deadline the request named from a client
/// knob that fired first. Only a request that named a deadline, whose span
/// has reached it, may name it here; every other timeout stays a plain
/// transport failure the retry ladder and the non-streaming fallback still
/// apply to.
fn deadline_elapsed(error: &reqwest::Error, deadline: Option<Duration>, started: Instant) -> bool {
    error.is_timeout()
        && deadline.is_some_and(|limit| started.elapsed().saturating_add(DEADLINE_SLACK) >= limit)
}

/// A send failure as the caller receives it: the carrier's own text, with
/// the crate's timeout prefix in front when the request's own deadline is
/// what elapsed.
///
/// A client read or connect timeout that fired first is not that deadline —
/// see [`deadline_elapsed`] — so it keeps the carrier's words alone and the
/// ladder treats it as any other transport failure.
fn transport_failure(
    error: &reqwest::Error,
    deadline: Option<Duration>,
    started: Instant,
) -> ApiError {
    if deadline_elapsed(error, deadline, started) {
        ApiError::http(format!("{TIMED_OUT_PREFIX}: {error}"))
    } else {
        ApiError::http(error.to_string())
    }
}

/// Splits a `reqwest::Response` into the seam's response.
///
/// The status and the headers are read once, here, before the body is
/// handed over as a stream of raw chunks — nothing is buffered. The seam
/// carries headers as strings, so a header whose value is not valid
/// UTF-8 (never a contract header) is left out; a sensitive mark on a
/// received value travels with it. The headers are listed in the order the
/// header map holds them — a name's values together, not where each sat on
/// the wire — so the wire's own sequence is not kept. A chunk that fails
/// to read is classified the way a failed send is: the carrier's own
/// words, with the crate's timeout prefix in front when the request's own
/// deadline is what elapsed — a client read or connect timeout that fired
/// first is not that deadline — and logged as a transport failure the way
/// a send's is. A deadline that fires while the body streams therefore
/// reads `request timed out: …` and answers [`ApiError::is_timeout`], where
/// the raw decode error named neither.
fn split_response(
    response: reqwest::Response,
    deadline: Option<Duration>,
    started: Instant,
) -> TransportResponse {
    let status = response.status().as_u16();
    let headers = response
        .headers()
        .iter()
        .filter_map(|(name, value)| seam_header(name.as_str(), value))
        .collect();
    let body = response.bytes_stream().map(move |chunk| {
        chunk.map(|bytes| bytes.to_vec()).map_err(|error| {
            let failure = transport_failure(&error, deadline, started);
            log_transport_failure(&failure.to_string());
            failure
        })
    });
    TransportResponse {
        status,
        headers,
        body: Box::pin(body),
    }
}

/// One received header as the seam holds it, or `None` for a value that
/// is not a string.
///
/// The name is lower-cased as HTTP spells it on the wire and as every
/// lookup expects it; a value `reqwest` will not render as `str` is not a
/// value the seam can carry, so it is skipped rather than garbled.
fn seam_header(name: &str, value: &reqwest::header::HeaderValue) -> Option<Header> {
    let text = value.to_str().ok()?;
    Some(Header {
        name: name.to_ascii_lowercase(),
        value: text.to_string(),
        sensitive: value.is_sensitive(),
    })
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    /// One request as the carrier builds it, short of sending it.
    fn built(
        client: &reqwest::Client,
        method: Method,
        headers: Vec<Header>,
        deadline: Option<Duration>,
    ) -> Result<reqwest::Request, reqwest::Error> {
        let request = TransportRequest {
            method,
            url: "https://example.test/v1/messages".to_string(),
            headers,
            body: b"{}".to_vec(),
            deadline,
        };
        request_builder(client, &request).body(request.body).build()
    }

    #[test]
    fn a_sensitive_header_keeps_its_mark_and_a_plain_one_stays_plain() {
        let client = reqwest::Client::new();
        let request = built(
            &client,
            Method::Post,
            vec![
                Header::sensitive("Authorization", "Bearer sk-live-1"),
                Header::new("X-Test", "v"),
            ],
            None,
        )
        .expect("a well-formed request builds");

        assert_eq!(request.method(), reqwest::Method::POST);
        assert_eq!(request.url().as_str(), "https://example.test/v1/messages");
        let headers = request.headers();
        let authorization = headers.get("authorization").expect("the credential rides");
        assert!(
            authorization.is_sensitive(),
            "the mark reaches the wire value"
        );
        assert_eq!(
            authorization.to_str().expect("visible ASCII"),
            "Bearer sk-live-1"
        );
        let plain = headers.get("x-test").expect("the plain header rides");
        assert!(!plain.is_sensitive(), "a plain header is not marked");
        assert_eq!(plain, "v");
    }

    #[test]
    fn a_get_is_addressed_as_a_get() {
        let client = reqwest::Client::new();
        let request = built(&client, Method::Get, Vec::new(), None).expect("a GET builds");
        assert_eq!(request.method(), reqwest::Method::GET);
        assert!(
            request.timeout().is_none(),
            "no deadline named, none applied"
        );
    }

    #[test]
    fn a_named_deadline_is_the_request_timeout_and_none_leaves_the_client_alone() {
        let client = reqwest::Client::new();
        let bounded = built(
            &client,
            Method::Post,
            Vec::new(),
            Some(Duration::from_secs(5)),
        )
        .expect("a bounded request builds");
        assert_eq!(request_timeout(&bounded), Some(Duration::from_secs(5)));
        let unbounded =
            built(&client, Method::Post, Vec::new(), None).expect("an unbounded request builds");
        assert_eq!(request_timeout(&unbounded), None);
    }

    /// The request's own timeout, as `reqwest` recorded it.
    fn request_timeout(request: &reqwest::Request) -> Option<Duration> {
        request.timeout().copied()
    }

    #[test]
    fn a_value_the_wire_cannot_carry_fails_the_build_without_naming_it() {
        let client = reqwest::Client::new();
        let error = built(
            &client,
            Method::Post,
            vec![Header::new("X-Test", "secret\r\ninjected")],
            None,
        )
        .expect_err("a control character in a value cannot build");
        assert!(
            !error.to_string().contains("secret"),
            "the diagnosis names the fault, never the value: {error}"
        );
        let sensitive = built(
            &client,
            Method::Post,
            vec![Header::sensitive("Authorization", "sk\r\n")],
            None,
        )
        .expect_err("a control character in a credential cannot build");
        assert!(
            !sensitive.to_string().contains("sk"),
            "a credential is never echoed: {sensitive}"
        );
    }

    /// Answers one request with a raw status line, the given header lines,
    /// and the body written in the given slices, then closes.
    async fn serve_once(
        status: &'static str,
        header_lines: Vec<Vec<u8>>,
        body: Vec<Vec<u8>>,
    ) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            drop(sock.read(&mut buf).await);
            let mut head = format!("HTTP/1.1 {status}\r\nConnection: close\r\n").into_bytes();
            for line in &header_lines {
                head.extend_from_slice(line);
                head.extend_from_slice(b"\r\n");
            }
            head.extend_from_slice(b"\r\n");
            sock.write_all(&head).await.unwrap();
            for piece in body {
                sock.write_all(&piece).await.unwrap();
                sock.flush().await.unwrap();
            }
            drop(sock.shutdown().await);
        });
        format!("http://{addr}")
    }

    async fn send_to(url: &str, headers: Vec<Header>) -> Result<TransportResponse, ApiError> {
        ReqwestTransport::new(reqwest::Client::new())
            .send(TransportRequest {
                method: Method::Post,
                url: url.to_string(),
                headers,
                body: b"{}".to_vec(),
                deadline: None,
            })
            .await
    }

    #[tokio::test]
    async fn a_response_splits_into_status_lowercase_headers_and_a_chunk_stream() {
        let url = serve_once(
            "200 OK",
            vec![
                b"Content-Type: application/json".to_vec(),
                b"X-Request-Id: req_7".to_vec(),
            ],
            vec![b"{\"ok\":".to_vec(), b"true}".to_vec()],
        )
        .await;
        let response = send_to(&url, Vec::new()).await.expect("the server answers");

        assert_eq!(response.status, 200);
        assert!(response.is_success());
        assert_eq!(response.header("content-type"), Some("application/json"));
        assert_eq!(response.header("X-REQUEST-ID"), Some("req_7"));
        let mut names: Vec<&str> = response
            .headers
            .iter()
            .map(|header| header.name.as_str())
            .collect();
        names.sort_unstable();
        assert_eq!(
            names,
            ["connection", "content-type", "x-request-id"],
            "every name is lower-cased; their order is the carrier's, not a promise"
        );
        let chunks: Vec<Vec<u8>> = response
            .body
            .map(|chunk| chunk.expect("the chunk reads"))
            .collect()
            .await;
        assert_eq!(chunks.concat(), b"{\"ok\":true}");
    }

    #[tokio::test]
    async fn a_repeated_header_name_is_listed_with_its_values_together() {
        let url = serve_once(
            "200 OK",
            vec![
                b"X-Multi: 1".to_vec(),
                b"X-Other: o".to_vec(),
                b"X-Multi: 2".to_vec(),
            ],
            vec![b"{}".to_vec()],
        )
        .await;
        let response = send_to(&url, Vec::new()).await.expect("the server answers");
        let names: Vec<&str> = response
            .headers
            .iter()
            .map(|header| header.name.as_str())
            .filter(|name| *name != "connection")
            .collect();
        let first = names
            .iter()
            .position(|name| *name == "x-multi")
            .expect("x-multi is listed");
        let last = names
            .iter()
            .rposition(|name| *name == "x-multi")
            .expect("x-multi is listed twice");
        assert_eq!(
            last,
            first.saturating_add(1),
            "a name's values sit together, not where each sat on the wire: {names:?}"
        );
        let multi: Vec<&str> = response
            .headers
            .iter()
            .filter(|header| header.name == "x-multi")
            .map(|header| header.value.as_str())
            .collect();
        assert_eq!(
            multi,
            ["1", "2"],
            "a name's values keep the order they arrived in"
        );
    }

    #[tokio::test]
    async fn a_header_that_is_not_a_string_is_left_out() {
        let url = serve_once(
            "200 OK",
            vec![b"X-Binary: \xff\xfe".to_vec(), b"X-Text: yes".to_vec()],
            vec![b"{}".to_vec()],
        )
        .await;
        let response = send_to(&url, Vec::new()).await.expect("the server answers");
        assert_eq!(
            response.header("x-binary"),
            None,
            "a value that is not UTF-8 cannot ride as a string"
        );
        assert_eq!(
            response.header("x-text"),
            Some("yes"),
            "its neighbours still do"
        );
    }

    #[tokio::test]
    async fn an_error_status_is_a_successful_send_the_caller_classifies() {
        let url = serve_once(
            "429 Too Many Requests",
            vec![b"Retry-After: 7".to_vec()],
            vec![b"slow down".to_vec()],
        )
        .await;
        let response = send_to(&url, Vec::new())
            .await
            .expect("an answered request never fails at the seam");
        assert_eq!(response.status, 429);
        assert!(!response.is_success());
        assert_eq!(response.header("retry-after"), Some("7"));
        let body: Vec<u8> = response.body.map(|chunk| chunk.unwrap()).concat().await;
        assert_eq!(body, b"slow down");
    }

    #[tokio::test]
    async fn a_transport_failure_is_an_http_error_with_no_status() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let error = send_to(&format!("http://{addr}"), Vec::new())
            .await
            .err()
            .expect("nothing listens there");
        assert!(matches!(error, ApiError::Http(..)), "{error}");
        assert_eq!(error.http_status(), None, "no answer means no status");
        assert!(
            !error.is_timeout(),
            "a refused connection is not the deadline: {error}"
        );
        assert_eq!(
            error.code(),
            crate::api::error::ErrorCode::HttpConnectionError
        );
    }

    #[test]
    fn failure_text_is_the_carriers_own_words_without_the_enum_prefix() {
        assert_eq!(failure_text(&ApiError::http("boom")), "boom");
        let other = ApiError::api("a double's own failure");
        assert_eq!(
            failure_text(&other),
            other.to_string(),
            "a non-wire error keeps its Display"
        );
    }

    #[tokio::test]
    async fn a_named_deadline_ends_a_server_that_never_answers() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hold = tokio::spawn(async move {
            let (_sock, _) = listener.accept().await.unwrap();
            std::future::pending::<()>().await;
        });
        let error = ReqwestTransport::new(reqwest::Client::new())
            .send(TransportRequest {
                method: Method::Get,
                url: format!("http://{addr}"),
                headers: Vec::new(),
                body: Vec::new(),
                deadline: Some(Duration::from_millis(100)),
            })
            .await
            .err()
            .expect("the deadline fires");
        hold.abort();
        assert!(matches!(error, ApiError::Http(..)), "{error}");
        assert!(error.is_timeout(), "the deadline names itself: {error}");
        assert!(
            error.to_string().contains("timed out"),
            "reqwest names the timeout: {error}"
        );
    }

    /// Serves every connection with a `200` head and one chunk, then holds
    /// the socket open: what a body that stalls mid-stream needs.
    async fn serve_head_then_stall() -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hold = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    drop(sock.read(&mut buf).await);
                    sock.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                          Connection: close\r\n\r\n",
                    )
                    .await
                    .unwrap();
                    sock.write_all(b"data: one\n\n").await.unwrap();
                    sock.flush().await.unwrap();
                    std::future::pending::<()>().await;
                });
            }
        });
        (format!("http://{addr}"), hold)
    }

    /// The first error the response's body yields, if any.
    async fn first_body_error(response: TransportResponse) -> Option<ApiError> {
        let mut body = response.body;
        while let Some(item) = body.next().await {
            if let Err(error) = item {
                return Some(error);
            }
        }
        None
    }

    #[tokio::test]
    async fn a_deadline_that_fires_while_the_body_streams_names_the_timeout() {
        // The carrier's total timeout covers the body as well as the send,
        // and reqwest reports a timeout that fires there as a decode failure
        // whose own words say nothing about a deadline. The body's errors go
        // through the same classification the send's do, so a deadline that
        // fires mid-stream reads `request timed out: …` and answers
        // `is_timeout` rather than passing for a corrupt body.
        let (url, hold) = serve_head_then_stall().await;
        let response = ReqwestTransport::new(reqwest::Client::new())
            .send(TransportRequest {
                method: Method::Post,
                url,
                headers: Vec::new(),
                body: b"{}".to_vec(),
                deadline: Some(Duration::from_millis(100)),
            })
            .await
            .expect("the response head arrives before the deadline fires");
        let error = first_body_error(response)
            .await
            .expect("the held-open body fails at the deadline");
        hold.abort();
        assert!(
            matches!(
                &error,
                ApiError::Http(message, _) if message.starts_with("request timed out")
            ),
            "the body's deadline names itself the way a send's does: {error}"
        );
        assert!(
            error.is_timeout(),
            "and answers the timeout question the probe asks: {error}"
        );
    }

    #[tokio::test]
    async fn a_client_read_timeout_is_not_the_requests_deadline() {
        // The client's read timeout fires with the same `reqwest` timeout
        // error a deadline would, so the predicate alone cannot name a
        // deadline: only a request that named one, whose span has reached
        // it, is prefixed. A read timeout that fired first stays a transport
        // failure the retry ladder and the non-streaming fallback still
        // apply to.
        let (url, hold) = serve_head_then_stall().await;
        let client = reqwest::Client::builder()
            .read_timeout(Duration::from_millis(100))
            .build()
            .expect("a client with a read timeout builds");
        let response = ReqwestTransport::new(client.clone())
            .send(TransportRequest {
                method: Method::Post,
                url: url.clone(),
                headers: Vec::new(),
                body: b"{}".to_vec(),
                deadline: None,
            })
            .await
            .expect("the response head arrives before the read timeout");
        let error = first_body_error(response)
            .await
            .expect("the stalled body fails at the read timeout");
        assert!(
            !error.is_timeout(),
            "no deadline named, so a read timeout is no deadline: {error}"
        );
        assert!(
            matches!(&error, ApiError::Http(message, _) if !message.starts_with("request timed out")),
            "and carries the carrier's own words alone: {error}"
        );

        let response = ReqwestTransport::new(client)
            .send(TransportRequest {
                method: Method::Post,
                url,
                headers: Vec::new(),
                body: b"{}".to_vec(),
                deadline: Some(Duration::from_secs(5)),
            })
            .await
            .expect("the second head arrives too");
        let error = first_body_error(response)
            .await
            .expect("the stalled body fails at the read timeout");
        hold.abort();
        assert!(
            !error.is_timeout(),
            "the read timeout fired long before the deadline, so it is not the \
             deadline: {error}"
        );
    }
}
