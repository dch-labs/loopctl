//! A transport double for the provider contract tests: it answers each
//! request from a script and keeps every request it was handed, so a test
//! reads exactly what a client built — method, URL, headers with their
//! sensitive marks, the serialized body — without a network.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use futures::Stream;
use loopctl::api::error::ApiError;
use loopctl::transport::{
    BoxSendFuture, Chunk, Header, HttpTransport, TransportRequest, TransportResponse,
};

/// How a scripted answer's body streams.
#[derive(Debug, Clone)]
pub enum Body {
    /// The given chunks, in order, then the end of the body.
    Chunks(Vec<Vec<u8>>),

    /// One chunk forever, counting how often the stream is polled — a body
    /// no cap can finish reading, for proving a reader stops asking.
    Endless {
        /// The chunk every poll yields.
        chunk: Vec<u8>,

        /// How many polls the stream has served so far.
        polls: Arc<AtomicUsize>,
    },
}

/// One scripted answer: the status, the headers, and how the body streams.
#[derive(Debug, Clone)]
pub struct Scripted {
    /// The status the answer carries.
    pub status: u16,

    /// The headers the answer carries, as the carrier would hold them.
    pub headers: Vec<Header>,

    /// How the body streams.
    pub body: Body,
}

impl Scripted {
    /// A `200` carrying a UTF-8 body in one chunk and no headers — so no
    /// `Content-Length`, the shape a chunked answer takes.
    pub fn ok(body: &str) -> Self {
        Self::status(200, Vec::new(), body)
    }

    /// The given status carrying a UTF-8 body and the given headers.
    pub fn status(status: u16, headers: Vec<Header>, body: &str) -> Self {
        Self {
            status,
            headers,
            body: Body::Chunks(vec![body.as_bytes().to_vec()]),
        }
    }

    /// A `200` whose body is `chunk` forever, with the poll counter the
    /// test reads to prove a bounded reader let go of the stream.
    pub fn endless(chunk: Vec<u8>) -> (Self, Arc<AtomicUsize>) {
        let polls = Arc::new(AtomicUsize::new(0));
        (
            Self {
                status: 200,
                headers: Vec::new(),
                body: Body::Endless {
                    chunk,
                    polls: Arc::clone(&polls),
                },
            },
            polls,
        )
    }
}

/// A transport that answers from a script and records what it was asked.
///
/// Answers are served in order; once the script is spent every answer is
/// an empty `200`, so a test that asked more than it scripted sees an
/// obvious failure downstream rather than a hang.
#[derive(Default)]
pub struct ScriptedTransport {
    /// The answers not yet given, oldest first.
    answers: Mutex<VecDeque<Scripted>>,

    /// Every request `send` received, in order.
    seen: Mutex<Vec<TransportRequest>>,
}

impl ScriptedTransport {
    /// A shared transport that answers with `answers` in order.
    pub fn shared(answers: Vec<Scripted>) -> Arc<Self> {
        Arc::new(Self {
            answers: Mutex::new(answers.into()),
            seen: Mutex::new(Vec::new()),
        })
    }

    /// Every request this transport was handed, in order.
    pub fn seen(&self) -> Vec<TransportRequest> {
        self.seen.lock().expect("seen lock").clone()
    }
}

impl std::fmt::Debug for ScriptedTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptedTransport")
            .field(
                "unanswered",
                &self.answers.lock().expect("answers lock").len(),
            )
            .field("seen", &self.seen.lock().expect("seen lock").len())
            .finish()
    }
}

impl HttpTransport for ScriptedTransport {
    fn send(
        &self,
        request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        let answer = self
            .answers
            .lock()
            .expect("answers lock")
            .pop_front()
            .unwrap_or_else(|| Scripted::ok(""));
        self.seen.lock().expect("seen lock").push(request);
        let body: Pin<Box<dyn Stream<Item = Result<Chunk, ApiError>> + Send>> = match answer.body {
            Body::Chunks(chunks) => {
                let chunks: Vec<Result<Chunk, ApiError>> = chunks.into_iter().map(Ok).collect();
                Box::pin(futures::stream::iter(chunks))
            }
            Body::Endless { chunk, polls } => Box::pin(CountingBody { chunk, polls }),
        };
        Box::pin(async move {
            Ok(TransportResponse {
                status: answer.status,
                headers: answer.headers,
                body,
            })
        })
    }

    fn name(&self) -> &'static str {
        "scripted"
    }
}

/// The stream behind [`Body::Endless`]: one chunk per poll, for as long as
/// it is polled, counting each.
struct CountingBody {
    /// The chunk every poll yields.
    chunk: Vec<u8>,

    /// How many polls have been served.
    polls: Arc<AtomicUsize>,
}

impl Stream for CountingBody {
    type Item = Result<Chunk, ApiError>;

    fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.polls.fetch_add(1, Ordering::SeqCst);
        Poll::Ready(Some(Ok(self.chunk.clone())))
    }
}
