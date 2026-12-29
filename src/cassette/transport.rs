//! The cassette transports: record or replay composed onto any provider
//! client through `with_transport`.
//!
//! [`ReplayTransport`] answers every request from a cassette — the
//! outbound-drift guard as a transport, so a client runs offline against the
//! bytes a provider once accepted, and a request built differently from the
//! recording fails the exchange by name instead of reaching a network. The
//! miss *is* the feature: it names the request, the cassette, and the rule
//! the request broke.
//!
//! [`RecordingTransport`] wraps the carrier a client already uses. It
//! forwards each exchange as it came — nothing about the live request or
//! response is rewritten — keeps what the scrub policy allows, and hands the
//! exchange to a [`Recorder`] once the body has been read to its end or
//! dropped, recording what was read either way. No task is spawned: the
//! recording happens on the reader's own polls, or in the body's drop.
//!
//! [`Cassette::from_env`] picks one from `LOOPCTL_CASSETTE` for a host that
//! wants the switch without the wiring: unset means no cassette at all.

use std::ffi::OsStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use futures::Stream;

use crate::api::error::ApiError;
use crate::error::recover_guard;
use crate::transport::{BoxSendFuture, Chunk, HttpTransport, TransportRequest, TransportResponse};

use super::MODE_ENV;
use super::format::{CassetteError, CassetteFile, Pair, WhenSpec, directory_provider, read_within};
use super::record::{Artifact, Attempt, Recorder, artifact_path};
use super::replay::{Miss, ReplayIndex, ReplayPolicy, method_name};
use super::scrub::{
    keep_request_headers, keep_response_header_pairs, origin_of, path_of, query_pairs,
    scan_for_secrets, scrubbed_query,
};

/// A cassette in memory, answering requests as a transport.
///
/// Nothing reaches a network: this is the outbound-drift guard as a transport,
/// so a suite runs offline against the bytes a provider once accepted.
/// A miss is the feature — it fails the exchange by name rather than serving
/// the wrong response.
#[derive(Debug)]
pub struct ReplayTransport {
    /// The indexed cassette every request is matched against.
    ///
    /// Built once from the file; a request never touches the disk again.
    /// A hit is served from the indexed interaction, a miss from the index's
    /// own naming of what the request lacked. Shared with the response
    /// futures, which do the lookup on their first poll.
    index: Arc<ReplayIndex>,

    /// How repeated matching requests pick among interactions.
    ///
    /// [`FirstMatch`](super::replay::ReplayPolicy::FirstMatch) unless set by
    /// [`with_policy`](Self::with_policy); read at each lookup, since the
    /// index is shared and the policy is the transport's.
    policy: ReplayPolicy,

    /// Whether every recorded origin must equal the request's, on any path.
    ///
    /// Off unless set by
    /// [`require_origin_match`](Self::require_origin_match); read at each
    /// lookup beside the policy, for the same reason.
    origin_required: bool,

    /// The `provider/scenario` a miss reports.
    ///
    /// Read from the file's directory and stem, so a host can tell which
    /// cassette a drifted request was held to.
    /// It closes every miss message, in square brackets.
    cassette_name: String,
}

impl ReplayTransport {
    /// Replay the cassette at `path`, named for misses by its directory and
    /// stem (`openai/minimal_text`).
    ///
    /// The name is the file's `provider/scenario`, read from its directory and
    /// stem the way [`CassetteFile::read`] reads the provider.
    /// A file that parses is indexed once; nothing is read again per request.
    ///
    /// # Errors
    ///
    /// Whatever [`CassetteFile::read`] refuses: an unreadable file, a shape or
    /// field the format does not define, a version other than 1, a file past
    /// [`CassetteFile::READ_LIMIT`], or the account of a refused session —
    /// its `refusals` marker — which is a record of what a session saw and
    /// no cassette to replay.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, CassetteError> {
        let path = path.as_ref();
        let file = CassetteFile::read(path)?;
        Ok(Self::from_file(file, cassette_name(path)))
    }

    /// Replay a cassette already in memory, reporting misses under
    /// `cassette_name`.
    ///
    /// For a cassette a host parsed or built itself, or one a recorder
    /// handed over through
    /// [`finish_checked`](crate::cassette::Recorder::finish_checked), which
    /// checks a live recording the way a write does — complete, scrubbed and
    /// scanned for secrets — before it gets here. The constructor takes the
    /// file as it comes and serves whatever it carries, so a host handing
    /// off a live recording uses that call rather than a `refusals` check and
    /// [`finish`](crate::cassette::Recorder::finish). The name is reported
    /// with every miss, so it should say where the cassette came from. The
    /// file is indexed once, here, and never read again.
    #[must_use]
    pub fn from_file(file: CassetteFile, cassette_name: impl Into<String>) -> Self {
        Self {
            index: Arc::new(ReplayIndex::new(file)),
            policy: ReplayPolicy::FirstMatch,
            origin_required: false,
            cassette_name: cassette_name.into(),
        }
    }

    /// The name a miss reports: the cassette's `provider/scenario`.
    ///
    /// For a host that reports the miss with the cassette it named.
    /// It is the `provider/scenario` of the file, or whatever
    /// [`from_file`](Self::from_file) was given.
    #[must_use]
    pub fn cassette_name(&self) -> &str {
        &self.cassette_name
    }

    /// Choose how repeated matching requests pick among interactions.
    ///
    /// Hold every recorded origin to the request's, on any path.
    ///
    /// Builder-style; off by default, so a cassette replays wherever it is.
    /// On, a request to a host the recording never spoke to is a miss even
    /// on a route recorded against one host — the check a capture keyed by
    /// absolute URL gave for free, and the one a host that uses replay to
    /// catch a wrong destination turns back on here. See
    /// [`ReplayIndex::require_origin_match`].
    #[must_use]
    pub fn require_origin_match(mut self) -> Self {
        self.origin_required = true;
        self
    }

    /// Builder-style; see [`ReplayPolicy`] and the policy's own doc for
    /// the order a sequence walks.
    ///
    /// [`FirstMatch`](super::replay::ReplayPolicy::FirstMatch) — the
    /// default — answers every identical request with the first recorded
    /// match; [`Sequential`](super::replay::ReplayPolicy::Sequential)
    /// walks the matching recordings in match order, one per request, so a
    /// recorded retry sequence replays as it happened.
    #[must_use]
    pub fn with_policy(mut self, policy: ReplayPolicy) -> Self {
        self.policy = policy;
        self
    }
}

impl HttpTransport for ReplayTransport {
    fn send(
        &self,
        request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        let index = Arc::clone(&self.index);
        let policy = self.policy;
        let origin_required = self.origin_required;
        let cassette_name = self.cassette_name.clone();
        Box::pin(async move {
            match index.find_under(&request, policy, origin_required) {
                Ok(interaction) => Ok(ReplayIndex::serve(interaction)),
                Err(miss) => Err(ApiError::config(miss_message(
                    &request,
                    &cassette_name,
                    &miss,
                ))),
            }
        })
    }

    fn name(&self) -> &'static str {
        "cassette-replay"
    }
}

/// A provider client's own carrier, wrapped so every exchange is recorded.
///
/// Forwards to the inner transport and records what the scrub policy allows
/// once each body has been read. Built around a shared [`Recorder`] with
/// [`new`](Self::new), for a host that writes the cassette itself, or around
/// a path with [`to_file`](Self::to_file), for one that wants the cassette
/// written for it.
///
/// A body the caller stops reading is recorded as far as it was read, and
/// the recording says so with `body_complete: false`. That is how most
/// streamed responses are recorded — a client drops the stream once the
/// provider's terminal event has arrived — so it is a fact for whoever
/// reads the cassette, not a fault: replay serves such a recording as it
/// is, and what the recorder refuses is a cut-off the carrier itself
/// reports as an error, which never becomes a recording at all.
///
/// # What a session retains
///
/// The tee copies every response chunk as the caller polls it, and the
/// [`Recorder`] keeps every completed exchange in memory until the
/// drop-time write, so a long session or a large response costs host
/// memory before publication and secret scanning — a streaming consumer
/// that would otherwise discard chunks as it reads them cannot, here.
/// [`with_max_response_bytes`](Self::with_max_response_bytes) bounds one
/// response and refuses a capture that passed it, the live response
/// untouched; nothing bounds the session as a whole, so a long or
/// large-response session sets a cap, records in shorter sessions, or
/// both. [`Cassette::from_env_with`] passes that cap to the recorder the
/// environment switch builds.
///
/// With `to_file`, the cassette is written when the transport *and* every
/// body it handed out have been dropped, so a stream that outlives the client
/// that opened it is still in the file.
#[derive(Debug)]
pub struct RecordingTransport {
    /// The carrier the exchange is forwarded through.
    ///
    /// The client's own transport, unchanged: the recording never stands
    /// between the provider and the request it accepted.
    /// Every exchange is forwarded through it first and recorded second.
    inner: Arc<dyn HttpTransport>,

    /// Where each completed exchange goes, and when the cassette is written.
    ///
    /// Shared with every body the transport tees, so the write waits for the
    /// last of them. A transport built with [`new`](Self::new) carries one
    /// without a path, so it never writes on its own.
    flush: Arc<Flush>,

    /// Most response bytes one exchange may buffer for its recording.
    ///
    /// `None` — the default — records every response whole. A body that
    /// grows past this cap stops being buffered: the exchange is refused
    /// (so a capture that lost one is never published as the whole) and
    /// announced on stderr, while the caller keeps receiving every chunk.
    /// Set by
    /// [`with_max_response_bytes`](Self::with_max_response_bytes).
    max_response_bytes: Option<usize>,
}

impl RecordingTransport {
    /// Forward through `inner`, recording each exchange into `recorder`.
    ///
    /// The host writes the cassette when its session is over, through
    /// [`Recorder::write`].
    /// Until then the recorder keeps every exchange, so the host can inspect
    /// or refuse it before anything touches a disk.
    #[must_use]
    pub fn new(inner: Arc<dyn HttpTransport>, recorder: Arc<Recorder>) -> Self {
        Self {
            inner,
            flush: Arc::new(Flush::new(recorder, None)),
            max_response_bytes: None,
        }
    }

    /// Cap how many response bytes one exchange buffers for recording.
    ///
    /// Builder-style; `None` — the default — records responses whole.
    /// When a body grows past `max_bytes`, the exchange stops being
    /// buffered and is refused like a binary body: the capture is
    /// incomplete, so a cassette is never published with the truncated
    /// body standing in for the whole, and a drop-time write says so on
    /// stderr. The live response is untouched — every chunk still
    /// reaches the caller, and the recording only stops growing.
    #[must_use]
    pub fn with_max_response_bytes(mut self, max_bytes: usize) -> Self {
        self.max_response_bytes = Some(max_bytes);
        self
    }

    /// Forward through `inner`, recording into a fresh [`Recorder`] for the
    /// provider `path`'s directory names, and write the cassette to `path`
    /// when the transport and every body it handed out have been dropped.
    ///
    /// The provider is read the way [`CassetteFile::read`] reads it — the
    /// directory the file sits in — so a recording and its replay agree on
    /// the wire's contract headers.
    /// A relative `path` is resolved against the working directory here, when
    /// the session is configured, and not at teardown: a host that changes
    /// directory before the last release still publishes, or retires, exactly
    /// where it meant to, and a bare filename takes its provider from the
    /// directory it lands in like any other spelling. Binding fails only when
    /// the working directory cannot be determined, and then the path is kept
    /// as given: the drop-time write fails on it and says so, unless the host
    /// has since moved somewhere it resolves — a host that must be certain
    /// passes an absolute path.
    /// A body still unread at that point is recorded as read up to its last
    /// chunk. A write the drop cannot complete — a refusal, a failure, or a
    /// capture the recorder refused or lost an exchange of, a carrier failing
    /// before its headers or mid-body included — is announced on stderr, the
    /// one channel a drop has, and the cassette that was already at `path`
    /// is cleared when there is one, it is a regular file, it reads as a
    /// cassette, and it can be — never one the session published to that path
    /// through [`recorder`](Self::recorder), and never a file that is no
    /// cassette, since a refusal decided from this session's own snapshot says
    /// nothing about what else the destination may hold; the
    /// notice says which. A secrets refusal removes it, since the one thing
    /// that must not stay on disk is text that carried a secret; any other
    /// refusal moves it aside as `<stem>.stale.<attempt>.yaml`, so a fixture a
    /// transient error would have cost survives beside the account of the
    /// refusal — the scrubbed capture, written as
    /// `<stem>.refused.<attempt>.yaml`, which a secrets refusal never writes.
    /// The account is written only when the capture passes both checks a
    /// publication passes: the scan, so a session whose response carried a
    /// credential leaves no account, and the size bound below, so a capture
    /// past it leaves none either; the earlier cassette is moved aside
    /// whatever becomes of the account.
    ///
    /// # What the account exposes
    ///
    /// The account is a copy of the session's traffic — every exchange's
    /// request and response bodies as the scrub policy leaves them — written
    /// beside the destination with the permissions the process gives a new
    /// file, in a directory the destination itself is readable in. The scrub
    /// policy keeps response bodies verbatim and the scan refuses only the
    /// shapes it knows, so confidential text a response carried reaches that
    /// file the way it would have reached the cassette: whoever can read the
    /// destination's directory can read the account until the operator
    /// removes it. A host that must not leave one writes nothing at all —
    /// record in a directory only its account can read, or give each
    /// recording session a destination whose directory is private, as the
    /// publication's own staging directory already is.
    ///
    /// # The bounds
    ///
    /// What this path publishes is bounded the way every publication is: a
    /// cassette whose serialized text passes `CassetteFile::READ_LIMIT`
    /// (`64 MiB`) is refused with [`CassetteError::TooLarge`], so a session
    /// whose exchanges add up past it publishes nothing and its destination
    /// is retired as any refused write's is — raising
    /// [`with_max_response_bytes`](Self::with_max_response_bytes) lets one
    /// response be captured, never published past that bound. The read that
    /// decides whether the file at the destination is a cassette is bounded
    /// too, so a fixture past the bound is left in place and named like one
    /// that is no cassette: a stale cassette that outgrew it survives the
    /// refusal, the price of reading at most `64 MiB` of a destination,
    /// whole and parsed, during a teardown. Either way the cassette left
    /// behind may be one this very path wrote on an earlier run; a host that
    /// needs freshness replays only after a checked [`Recorder::write`].
    /// The removal and the notice are best effort: should the removal fail
    /// while stderr also refuses the notice, the earlier cassette stays and
    /// nothing is said, so a host that must know publication succeeded — or
    /// whose cassettes may outgrow the bound — uses [`new`](Self::new) and
    /// [`Recorder::write`] and checks its result. The move-aside and the
    /// refused capture are best effort the same way: a destination whose
    /// directory will not take either keeps whatever it could write, and the
    /// notice says only what it knows.
    /// Nothing is written when nothing was recorded and nothing was refused,
    /// so a session that never reached the provider leaves no empty cassette
    /// — and whatever was at `path` stays.
    /// Publication is reported to nobody but stderr: a host that must know
    /// the cassette at `path` is this session's, because it replays it next,
    /// uses [`new`](Self::new) and [`Recorder::write`], which returns the
    /// refusal or the failure.
    ///
    /// One recording session owns a path at a time. A session that still
    /// holds a send or a body publishes when the last of them is gone, so a
    /// successor recording to the same path can be overwritten by that late
    /// write: settle the old session first — let its sends resolve and its
    /// bodies drop — or give each session a path of its own.
    ///
    /// The session holds every completed exchange in memory until that
    /// write; the type's doc says what that costs and how a cap bounds it.
    ///
    /// Retirement assumes this session is the only writer at `path` while it
    /// runs. It checks what sits there, reads it, and removes it through
    /// three separate path operations, so a concurrent local writer could
    /// swap the entry between them — a FIFO where the cassette was would
    /// hold the drop-time removal, and a different file would be unlinked
    /// unexamined. Nothing here coordinates writers at a destination: a host
    /// that may have one gives each recording session a path of its own,
    /// which the paragraph above already asks for the write's sake.
    #[must_use]
    pub fn to_file(inner: Arc<dyn HttpTransport>, path: impl AsRef<Path>) -> Self {
        let path = path.as_ref();
        let bound = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        Self {
            inner,
            flush: Arc::new(Flush::new(
                Arc::new(Recorder::new(directory_provider(&bound))),
                Some(bound),
            )),
            max_response_bytes: None,
        }
    }

    /// The recorder exchanges go to.
    ///
    /// The handle a host reads or writes through when it keeps the cassette in
    /// its own hands.
    /// With [`to_file`](Self::to_file) the drop writes it, so a host rarely
    /// needs this; a host that wants to publish to the automatic path itself
    /// while the session is still recording is better served by
    /// [`new`](Self::new), which writes only when told. Whatever the route,
    /// writes through one recorder take turns, so a manual write and the
    /// drop-time one never share the staging file nor commit out of order.
    #[must_use]
    pub fn recorder(&self) -> Arc<Recorder> {
        Arc::clone(&self.flush.recorder)
    }
}

impl HttpTransport for RecordingTransport {
    fn send(
        &self,
        request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        let head = kept_head(&request);
        let request_body = request.body.clone();
        let mut slot = self.flush.body_opened();
        let inner = Arc::clone(&self.inner);
        let max_response_bytes = self.max_response_bytes;
        Box::pin(async move {
            slot.polled = true;
            let TransportResponse {
                status,
                headers,
                body,
            } = match inner.send(request).await {
                Ok(response) => {
                    slot.answered = true;
                    response
                }
                Err(error) => {
                    slot.answered = true;
                    slot.flush.recorder.refuse_exchange();
                    return Err(error);
                }
            };
            let response_headers = keep_response_header_pairs(&headers);
            let body = Box::pin(TeeBody {
                inner: body,
                head,
                request_body,
                status,
                response_headers,
                slot,
                buffer: Vec::new(),
                recorded: false,
                max_response_bytes,
                overflowed: false,
                refused: false,
            });
            Ok(TransportResponse {
                status,
                headers,
                body,
            })
        })
    }

    fn name(&self) -> &'static str {
        "cassette-record"
    }
}

impl Drop for RecordingTransport {
    fn drop(&mut self) {
        self.flush.transport_closed();
    }
}

/// The end of a recording session: where the exchanges go, and the moment
/// the cassette is written.
///
/// The transport, every send it issued, and every body it handed out hold a
/// handle. The cassette is written when the transport has been dropped and
/// no send or body is outstanding, so a stream that outlives the client that
/// opened it is still in the file, and a send cancelled before its response
/// releases its handle as surely as one that completes.
/// A refused or failed write is announced on stderr, the one channel a drop
/// has.
#[derive(Debug)]
struct Flush {
    /// The recorder the exchanges go to.
    ///
    /// One recorder per transport, shared by every body it hands out, so the
    /// exchanges land in the order they were served. The recorder outlives
    /// the transport when a body does, which is what lets a late body record.
    recorder: Arc<Recorder>,

    /// The cassette written at the end, if any.
    ///
    /// `None` for a transport built with [`RecordingTransport::new`], whose
    /// host writes it itself. Bound to an absolute path by
    /// [`to_file`](RecordingTransport::to_file) when the session is
    /// configured, so teardown publishes exactly where it meant to.
    path: Option<PathBuf>,

    /// What the write waits on.
    ///
    /// The transport's being alive, the outstanding sends and bodies, and
    /// whether a write already happened; all under one mutex. The write
    /// holds that mutex for its whole duration, so the state it decides on
    /// is the state it publishes.
    state: Mutex<FlushState>,
}

/// What [`Flush`] waits on before it writes.
///
/// Read and written under the flush's mutex, which the write itself holds
/// from its decision to its last byte, so two releases never act on the
/// same state at once. Every field changes under that lock and nowhere else.
#[derive(Debug)]
struct FlushState {
    /// Cleared when the transport is dropped.
    ///
    /// The first of the two releases: a body may still be unread, and the
    /// write waits for it. A transport that was never built with a path has
    /// nothing to write either way.
    transport_alive: bool,

    /// Sends in flight and bodies handed out, none yet released.
    ///
    /// A send counts from the moment it is issued, before its response
    /// arrives, so a transport dropped while a send is pending writes
    /// nothing until that send is over. The slot that holds the count is
    /// released by a response, a failure, or a cancellation alike, so no send
    /// can hold the final write open for good.
    bodies: usize,

    /// Set once the cassette has been written, so the second of two releases
    /// finds nothing to do.
    ///
    /// Set under the state lock by the one release that writes and read first
    /// by every release after it, so a transport's drop and a body's drop can
    /// both land here and only one of them writes. Nothing clears it again: a
    /// body can no longer open once the transport is gone, so the one write is
    /// the last.
    written: bool,
}

impl Flush {
    /// A flush for `recorder`'s cassette at `path`, if any, with the transport
    /// alive and no body handed out.
    ///
    /// The starting state every recording session shares with its first
    /// slot: nothing outstanding. Were the transport dropped at once, its own
    /// release would be the one that writes.
    fn new(recorder: Arc<Recorder>, path: Option<PathBuf>) -> Self {
        Self {
            recorder,
            path,
            state: Mutex::new(FlushState {
                transport_alive: true,
                bodies: 0,
                written: false,
            }),
        }
    }

    /// A send issued or a body handed out: the write waits for its end.
    ///
    /// The slot handed back releases the count when it drops, so a send
    /// cancelled before its response arrives releases it too. It also tells
    /// a send that ran and was then abandoned from one that never ran, since
    /// only the first may have reached the provider.
    fn body_opened(self: &Arc<Self>) -> SendSlot {
        let mut state = recover_guard(self.state.lock());
        state.bodies = state.bodies.saturating_add(1);
        SendSlot {
            flush: Arc::clone(self),
            polled: false,
            answered: false,
        }
    }

    /// A send over — its body dropped, the carrier failed, or the send future
    /// cancelled: write if the transport is gone and nothing else is
    /// outstanding.
    ///
    /// Runs from the slot's own drop, so every way a send ends lands here,
    /// including one nobody polled. The count never goes below zero, so a
    /// release without a matching open is harmless rather than a panic.
    fn body_closed(&self) {
        let mut state = recover_guard(self.state.lock());
        state.bodies = state.bodies.saturating_sub(1);
        drop(state);
        self.write_if_done();
    }

    /// The transport dropped: write if no body is unread.
    ///
    /// A send still pending keeps the count above zero, so the write waits
    /// for that send to resolve or fail and its body to be dropped. The
    /// release is the transport's own `Drop`, so it runs exactly once.
    fn transport_closed(&self) {
        recover_guard(self.state.lock()).transport_alive = false;
        self.write_if_done();
    }

    /// Write the cassette once nothing is left to wait for, under the lock.
    ///
    /// The write holds the state lock from its decision to its last byte, so
    /// two releases — a transport drop on one thread, a body's drop on
    /// another — never write at once, never share the staging file, and never
    /// commit a snapshot out of order. The lock is let go before a refusal or
    /// a failure is announced, so a stderr that blocks cannot hold another
    /// release's drop open.
    /// A write that fails clears the cassette that was already at the path:
    /// nobody is told of the failure but stderr, and the one thing worse than
    /// no cassette is the previous run's served as this one's. What becomes
    /// of it depends on the refusal: a secrets refusal removes it, since
    /// the one thing that must not stay on disk is the text that carried a
    /// secret; any other refusal — a carrier that failed, a response that
    /// outgrew the cap, an exchange the recorder lost — renames it aside
    /// as `<stem>.stale.<attempt>.yaml`, so yesterday's fixture survives a
    /// transient error and the next replay still misses, and the refused
    /// capture is written beside it as `<stem>.refused.<attempt>.yaml`, the
    /// account of what went wrong. The clearing runs under the recorder's
    /// turn, so a host publishing through the handle cannot land between
    /// the failure and it, and never when the session has published
    /// through the handle —
    /// what is at the path is then its own. A capture the recorder refused
    /// or lost an exchange of fails the write the same way, so an
    /// incomplete cassette is never published in place of a complete one,
    /// and a capture that lost its only exchange takes this path rather
    /// than the no-capture one.
    fn write_if_done(&self) {
        let mut state = recover_guard(self.state.lock());
        if state.transport_alive || state.bodies != 0 || state.written {
            return;
        }
        state.written = true;
        let Some(path) = &self.path else {
            return;
        };
        if self.recorder.is_empty() && self.recorder.refusals() == 0 {
            return;
        }
        let (result, retired) = self
            .recorder
            .write_or_retire(path, |error, refused, attempt| {
                let earlier = retire_earlier(path, error, attempt);
                (earlier, refused)
            });
        drop(state);
        if let Err(error) = result {
            let (earlier, refused) = retired.unwrap_or((Earlier::Published, None));
            announce(format_args!(
                "cassette: the recording was not written to {}: {}; {}{}",
                path.display(),
                refusal_summary(&error),
                earlier,
                refused
                    .as_deref()
                    .map_or_else(String::new, refused_capture_notice)
            ));
        }
    }
}

/// The response cap the switch records a session under.
///
/// The host's figure when it set one, and otherwise
/// [`DEFAULT_MAX_RESPONSE_BYTES`]: the switch is turned on by hosts that
/// never think about a cap, and an unbounded buffer behind a switch is the
/// one default this path cannot keep. One function, so the rule is pinned
/// where it is made rather than through a fixture the size of the default.
fn response_cap(configured: Option<usize>) -> usize {
    configured.unwrap_or(DEFAULT_MAX_RESPONSE_BYTES)
}

/// The response cap the environment switch records under unless the host
/// set one: 64 `MiB` of a single response, buffered for its recording.
///
/// `LOOPCTL_CASSETTE=record` is the path a CI host turns on and walks away
/// from, and without a cap it buffers every response whole — twice, once
/// for the client and once for the recording — with nothing bounding the
/// second copy. A generous default bounds that copy for a host that never
/// thought about it, while a body past it is refused the way any capped
/// body is: the capture is incomplete, the drop-time write says so, and
/// the live response reaches the caller untouched. A host that records
/// responses larger than this sets `CassetteOptions::max_response_bytes`
/// itself, to a higher figure or to a tighter one.
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;

/// Most bytes of the file at a recording's destination that its
/// retirement reads to decide whether it is a cassette.
///
/// The bound a retirement reads its destination under: the one every
/// reader of a cassette shares, so a host opening a file and a teardown
/// clearing one agree on what is too large to be read.
const RETIRE_READ_LIMIT: u64 = CassetteFile::READ_LIMIT;

/// What became of the cassette a failed publication found at the path.
///
/// Spelled into the drop-time notice, so the notice never claims a removal
/// that did not happen. The outcome is decided by one removal or one
/// rename-aside, each with three results, with three variants for entries
/// that are never touched: a path the session has itself published to, a
/// file that is no cassette, and one too large to be read as one.
#[derive(Debug)]
enum Earlier {
    /// There was none to remove.
    ///
    /// Nothing was at the path, so nothing can replay as this run's. The
    /// notice says there was nothing rather than staying silent about it.
    Absent,

    /// It was removed, so it cannot replay as this run's.
    ///
    /// The outcome the notice promises when it can. It is the common case:
    /// a re-recording over an earlier cassette of the same path.
    Removed,

    /// It was removed rather than kept aside: the scanner found a secret
    /// in it.
    ///
    /// A non-secret refusal keeps yesterday's fixture as
    /// `<stem>.stale.<attempt>.yaml`, but text that carried a secret is the
    /// one thing that must not stay readable on disk, whichever session's
    /// text it was. So a fixture the scanner refuses is removed the way a
    /// secrets refusal removes one: no stale copy, nothing to replay.
    RemovedAsSecret,

    /// It is still there: the removal failed, and it may replay as this run's.
    ///
    /// The error rides into the notice, so a reader knows not to trust the
    /// path. The cassette there is stale by this run's account, and still
    /// readable.
    Kept(std::io::Error),

    /// Nothing was removed: the cassette there is this session's own.
    ///
    /// A host published to this very path through the handle before the
    /// drop-time write, and that write then failed. The file at the path is
    /// the one the host was told was written, not a stale one, so it is left
    /// in place; a cassette the host published to some other path says
    /// nothing about this one.
    Published,

    /// Nothing was removed: what sits at the path is no regular file that
    /// reads as a cassette.
    ///
    /// The destination may hold a file the recording workflow never wrote, or
    /// an entry that is not a file at all — a pipe, which would hold the very
    /// read that decides — and a refusal computed from this session's own
    /// snapshot says nothing about either. Both are left in place and named,
    /// so the host knows the path still holds something it did not get from a
    /// recording.
    Unrecognized,

    /// It was moved aside as `<stem>.stale.<attempt>.yaml`, so it cannot
    /// replay as this run's — and it survives.
    ///
    /// The outcome of every refusal but a secrets one: a carrier that
    /// failed, a response that outgrew the cap, an exchange the recorder
    /// lost. Yesterday's cassette is a fixture a transient error should
    /// not cost, so it keeps its stem under a new suffix beside the
    /// refused capture, and replay misses under the original name as it
    /// would have after a removal; an operator who wants it back renames
    /// it, and one who does not deletes it.
    Stale,

    /// Nothing was removed: what sits at the path is larger than the
    /// retirement reads.
    ///
    /// The read that decides whether a file is a cassette is bounded by
    /// [`RETIRE_READ_LIMIT`]: a destination up to it is read whole and
    /// parsed during the teardown, a larger one not at all — a host that left
    /// a large file there pays nothing for the refusal. The cost is this
    /// outcome: a stale cassette that outgrew the bound is kept and may
    /// replay as this run's, so the notice says it may.
    Oversized,
}

impl fmt::Display for Earlier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Absent => write!(f, "no cassette was there"),
            Self::Removed => write!(
                f,
                "an earlier cassette there was removed so it is not replayed as this run's"
            ),
            Self::RemovedAsSecret => write!(
                f,
                "an earlier cassette there carried a secret and was removed, not kept aside, so it is not replayed as this run's"
            ),
            Self::Stale => write!(
                f,
                "an earlier cassette there was moved aside as a stale one so it is not replayed as this run's"
            ),
            Self::Kept(error) => write!(
                f,
                "an earlier cassette there could not be removed ({error}) and may replay as this run's"
            ),
            Self::Published => write!(
                f,
                "the cassette there is this session's own publication and was left in place"
            ),
            Self::Unrecognized => write!(
                f,
                "the file there does not read as a cassette and was left in place"
            ),
            Self::Oversized => write!(
                f,
                "the file there is larger than a cassette is read for and was left in place; if it is a stale recording it may replay as this run's"
            ),
        }
    }
}

/// Name the refused capture the notice points the operator at.
///
/// One clause, appended to the notice's account of the earlier cassette:
/// where the scrubbed record of the refused session was written, so an
/// operator who reads the one line on stderr knows where the rest of the
/// account is without guessing the convention.
fn refused_capture_notice(path: &Path) -> String {
    format!("; the refused capture was written to {}", path.display())
}

/// Clear the cassette at `path` once this run's publication has failed, so
/// a stale one is not replayed as this run's.
///
/// How depends on the refusal. A secrets refusal removes the file: the one
/// thing that must not stay on disk is text that carried a secret, and the
/// earlier cassette is removed under the rule below. Any other refusal
/// renames it aside as `<stem>.stale.<attempt>.yaml` — yesterday's fixture
/// survives a carrier error or a lost exchange, replay still misses under
/// its own name, and an operator who wants it back renames it — and only
/// when that rename cannot happen is the removal rule below applied. The
/// stamp is the attempt's, allocated once for the whole attempt, so the
/// stale copy and the refused account written beside it name the same
/// attempt and neither lands on an earlier attempt's artifacts.
/// In every case only a regular file that reads as a cassette is touched:
/// the destination
/// may hold something the recording workflow never wrote, and a refusal
/// decided from this session's own snapshot was decided before that file was
/// read. The entry's type is checked before it is opened — a pipe or a socket
/// at the destination would hold the very read that decides, under the locks
/// the teardown holds — and its size before it is read, so a file past the
/// bound is never read at all while one within it is read whole and parsed:
/// anything that is not a regular file, is larger than
/// [`RETIRE_READ_LIMIT`], or does not read as a cassette is left alone and
/// named. Attempted when there is a
/// cassette and it can be removed, and saying so either way. The outcome
/// rides into the drop-time notice, which never claims a removal that did not
/// happen.
///
/// The three steps are three path operations, each resolving `path` afresh,
/// so the guarantee holds under one precondition: no other writer replaces
/// the entry while the retirement runs. A swap between the type check and the
/// read could put a pipe where a regular file was checked, and a swap
/// before the removal could unlink a file nobody examined. Opening once
/// would not close the second gap — comparing identity before unlinking
/// still leaves a race — so the precondition is stated rather than chased.
fn retire_earlier(path: &Path, error: &CassetteError, attempt: &Attempt) -> Earlier {
    if matches!(error, CassetteError::Secrets(_)) {
        return retire_earlier_as(path, Earlier::Removed, None);
    }
    match artifact_path(path, Artifact::Stale, attempt) {
        Some(target) => retire_earlier_as(path, Earlier::Stale, Some(&target)),
        None => retire_earlier_as(path, Earlier::Removed, None),
    }
}

/// Remove the entry at `path`, answering `outcome` once it is gone.
///
/// One removal for the two outcomes that remove: a secrets refusal, which
/// keeps nothing, and a fixture the scanner refuses, which is kept aside
/// under no name either. Either way the outcome is the notice's, and a
/// removal that fails names the error rather than claiming the removal.
fn remove_earlier(path: &Path, outcome: Earlier) -> Earlier {
    match std::fs::remove_file(path) {
        Ok(()) => outcome,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Earlier::Absent,
        Err(error) => Earlier::Kept(error),
    }
}

/// Clear the cassette at `path` for a non-secret refusal.
///
/// The rename-aside is tried first, when `target` names one, and the
/// removal only when the path cannot carry a stale name. Either way the
/// entry is examined before it is moved: its type before it is opened, its
/// size before it is read, so a file past the bound is never read whole
/// and parsed during a teardown, and a file that is no cassette is left
/// alone and named.
///
/// The text the move would keep is scanned the way a publication is, since
/// the fixture at the destination may be one the host supplied by other
/// means and never passed the checked writer: what a secret carried is the
/// one thing that must not stay readable on disk, so a fixture the scanner
/// refuses is removed rather than renamed, and the notice says which
/// happened. The rename grants nothing new — the file was already there
/// under its own name — which is why the scan decides only whether to keep
/// it, never whether it may be touched.
///
/// A move that cannot happen is a removal: the one guarantee the retirement
/// keeps is that the destination does not replay as this run's, and a name
/// the filesystem will not represent — a stem already at the length limit,
/// with the suffix and the attempt pushed past it — is the case a kept
/// fixture would leave replayable where the merge base would have unlinked
/// it. So a rename that fails for any reason but a vanished source falls
/// back to the removal rule, and the notice spells the removal it made.
fn retire_earlier_as(path: &Path, outcome: Earlier, target: Option<&Path>) -> Earlier {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() => metadata,
        Ok(_) => return Earlier::Unrecognized,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Earlier::Absent;
        }
        Err(error) => return Earlier::Kept(error),
    };
    if metadata.len() > RETIRE_READ_LIMIT {
        return Earlier::Oversized;
    }
    let text = match read_within(path, RETIRE_READ_LIMIT) {
        Ok(text) => text,
        Err(CassetteError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Earlier::Absent;
        }
        Err(_) => return Earlier::Unrecognized,
    };
    if CassetteFile::parse(&text, &directory_provider(path)).is_err() {
        return Earlier::Unrecognized;
    }
    let Some(target) = target else {
        return remove_earlier(path, outcome);
    };
    if !scan_for_secrets(&text).is_empty() {
        return remove_earlier(path, Earlier::RemovedAsSecret);
    }
    if target.exists() {
        return Earlier::Kept(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "{}: an earlier attempt's copy is already there",
                target.display()
            ),
        ));
    }
    match std::fs::rename(path, target) {
        Ok(()) => outcome,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Earlier::Absent,
        Err(_) => remove_earlier(path, Earlier::Removed),
    }
}

/// Say `message` on stderr, as well as stderr allows.
///
/// The one channel a drop has, and not a reliable one: `eprintln!` panics
/// when the write fails, and a panic inside a drop takes the cleanup down
/// with it. So the write is attempted and its failure dropped — a diagnostic
/// that cannot be delivered is lost, never turned into a second failure.
fn announce(message: fmt::Arguments<'_>) {
    announce_to(&mut std::io::stderr().lock(), message);
}

/// [`announce`] against `writer`, for a pin that hands it a refusing one.
///
/// Every result is dropped: the message is one line, and a writer that
/// refuses it is a lost diagnostic, not an error to raise. The flush is
/// attempted too, for a stderr that buffers.
fn announce_to(writer: &mut dyn std::io::Write, message: fmt::Arguments<'_>) {
    let _unused = writer.write_fmt(format_args!("{message}\n"));
    let _unused = writer.flush();
}

/// The refusal to announce at drop time, without the credential it refused.
///
/// The scanner's findings name the token shapes they matched together with
/// the matched values — right for a caller holding the cassette, wrong for a
/// process's stderr, which diagnostic readers and logs may retain. A secrets
/// refusal is announced by count alone; every other refusal reads as it does
/// for a caller.
fn refusal_summary(error: &CassetteError) -> String {
    match error {
        CassetteError::Secrets(violations) => format!(
            "{} finding(s) the scanner refused; the matched values are withheld from this log",
            violations.len()
        ),
        other => other.to_string(),
    }
}

/// The body of a recorded response: the inner carrier's chunks as they came,
/// read once into the recording.
///
/// Records when the inner stream ends or when the body is dropped — a caller
/// that stops reading early has its partial body recorded, and nothing waits
/// on a stream nobody polls.
/// The recording happens on the reader's own polls; no task is spawned.
/// An inner carrier that fails mid-body is not a recording of what the
/// provider returned, so the exchange is dropped, counted as a refusal so
/// the capture is not published as the whole, and the failure announced.
struct TeeBody {
    /// The inner carrier's body, forwarded chunk for chunk.
    ///
    /// Polled by the reader, never ahead of it.
    /// Each chunk is appended to the buffer and then handed on unchanged.
    inner: Pin<Box<dyn Stream<Item = Result<Chunk, ApiError>> + Send>>,

    /// The request's kept head, as the scrub policy records it.
    ///
    /// Method, path, scrubbed query, and allowlisted headers; its body is
    /// filled in from `request_body` at the recording.
    /// Kept when the request was forwarded, so a request the client later
    /// mutates is recorded as it was sent.
    head: WhenSpec,

    /// The request's body bytes, as sent.
    ///
    /// Kept verbatim so the recording can refuse a binary body by name.
    /// A text body is recorded as the `when` side's `body`.
    request_body: Vec<u8>,

    /// The response status.
    ///
    /// Recorded as answered, errors included — a 429 cassette must replay as
    /// a 429.
    /// The client sees the same status on the way through.
    status: u16,

    /// The response's allowlisted headers.
    ///
    /// `content-type` and `retry-after` alone, as the scrub policy keeps them.
    /// The client's response still carries every header the provider sent.
    response_headers: Vec<Pair>,

    /// The send's claim on the flush, taken over from the send future when
    /// the response arrived.
    ///
    /// The exchange is recorded through it, and it is released when this body
    /// drops — after the recording — so the final write sees both. A body that
    /// outlives the transport holds the write open through this slot and no
    /// other way.
    slot: SendSlot,

    /// The response bytes read so far.
    ///
    /// What the exchange is recorded with when the body ends or is dropped.
    /// Grows by exactly the chunks the caller was handed.
    buffer: Vec<u8>,

    /// Whether the exchange has been recorded, or dropped as unrecordable.
    ///
    /// An end followed by a drop records once: the first of the two wins and
    /// the second finds nothing to do.
    /// A body that ends normally is recorded on its last poll, so a caller
    /// that drops it afterwards changes nothing.
    recorded: bool,

    /// The recording cap this body was handed, if any.
    ///
    /// Carried from the transport's
    /// [`RecordingTransport::with_max_response_bytes`].
    max_response_bytes: Option<usize>,

    /// Whether the body outgrew `max_response_bytes` before it ended.
    ///
    /// Once set, the buffer stops growing, the recorder has been told the
    /// capture lost this exchange, and `record` becomes a no-op — so the
    /// truncated prefix is never recorded as the whole body.
    overflowed: bool,

    /// Whether this exchange was already counted as lost.
    ///
    /// The cap and a carrier failure can both befall one exchange, in
    /// either order; the recorder counts the exchange once, through
    /// [`refuse_once`](Self::refuse_once), whichever came first.
    refused: bool,
}

impl TeeBody {
    /// Count this exchange as lost, once, whichever event lost it.
    ///
    /// The cap and a carrier failure each announce their own notice
    /// afterwards; only the first of them reaches the recorder, so a
    /// capture that lost one exchange reports one refusal.
    fn refuse_once(&mut self) {
        if !self.refused {
            self.refused = true;
            self.slot.flush.recorder.refuse_exchange();
        }
    }

    /// Hand the exchange to the recorder with whatever body was read.
    ///
    /// Once per body: the first of an end or a drop records, the second finds
    /// nothing to do.
    /// A refusal from the recorder — a binary body — is announced on stderr, a
    /// drop having no other channel.
    fn record(&mut self, complete: bool) {
        if self.recorded {
            return;
        }
        self.recorded = true;
        if self.overflowed {
            return;
        }
        let when = self.head.clone();
        if let Err(error) = self.slot.flush.recorder.record_exchange(
            when,
            &self.request_body,
            self.status,
            &self.response_headers,
            &self.buffer,
            complete,
        ) {
            self.slot.flush.recorder.refuse_exchange();
            announce(format_args!(
                "cassette: an exchange was not recorded: {error}"
            ));
        }
    }
}

impl Stream for TeeBody {
    type Item = Result<Chunk, ApiError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if !this.overflowed
                    && let Some(limit) = this.max_response_bytes
                    && this.buffer.len().saturating_add(chunk.len()) > limit
                {
                    this.overflowed = true;
                    this.buffer.clear();
                    this.buffer.shrink_to_fit();
                    this.refuse_once();
                    announce(format_args!("{RESPONSE_LIMIT_NOTICE} ({limit} bytes)"));
                }
                if !this.overflowed {
                    this.buffer.extend_from_slice(&chunk);
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(error))) => {
                if !this.recorded {
                    this.recorded = true;
                    this.refuse_once();
                    announce(format_args!("{MID_BODY_FAILURE_NOTICE}"));
                }
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                this.record(true);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for TeeBody {
    fn drop(&mut self) {
        self.record(false);
    }
}

/// A send's claim on the flush.
///
/// Opened when the send is issued and held by the send future until the
/// response arrives, then moved into the body it tees. Dropping the guard is
/// what releases the count, so a future cancelled before its response — when
/// neither the error branch nor the body's drop ever runs — still releases
/// it, and the final write is never held open by a send nobody is polling.
struct SendSlot {
    /// The flush this slot holds a count on.
    ///
    /// Shared with the transport and every other slot it issued. The last
    /// release is the one that writes, and this is where it counts down.
    flush: Arc<Flush>,

    /// Whether the send's future was ever polled.
    ///
    /// Set the moment the future first runs. A future dropped before that
    /// never reached the carrier, so the host cancelled a send the provider
    /// never saw; one dropped after it may have.
    polled: bool,

    /// Whether the carrier answered — a response head or a returned error.
    ///
    /// Set before the head is handed on and before an error is returned. A
    /// slot that drops with the future already answered is a completed
    /// exchange, recorded or counted, and not a lost one.
    answered: bool,
}

impl Drop for SendSlot {
    fn drop(&mut self) {
        if self.polled && !self.answered {
            self.flush.recorder.refuse_exchange();
        }
        self.flush.body_closed();
    }
}

/// The notice for an exchange the carrier failed to finish.
///
/// The failure itself is reported to the caller, who decides what to do with
/// its text. The process's stderr learns only that an exchange went
/// unrecorded, since a carrier's error can carry request context a host
/// would never have logged.
const MID_BODY_FAILURE_NOTICE: &str =
    "cassette: an exchange was not recorded: the carrier failed mid-body";

/// The notice for an exchange whose response outgrew the recording cap.
///
/// The caller still received the whole response: only the recording was
/// dropped, so the notice names the cap and nothing else.
const RESPONSE_LIMIT_NOTICE: &str =
    "cassette: an exchange was not recorded: the response passed the recording limit";

/// The host's switch between record, replay, and no cassette.
///
/// The variable it reads is [`MODE_ENV`], the same one
/// [`CassetteMode`](super::CassetteMode) reads.
/// The two disagree on unset on purpose: a replay suite always has a cassette
/// to serve from, while a host that never heard of one must run unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cassette;

impl Cassette {
    /// The transport `LOOPCTL_CASSETTE` asks for around `inner`, or `None`
    /// when it asks for none.
    ///
    /// Unset or empty — the default — is `Ok(None)`: a host that never heard
    /// of cassettes runs unchanged. `record` wraps `inner` in a
    /// [`RecordingTransport`] that writes `path` when dropped, and needs the
    /// inner transport to forward through. Any other value — `replay`
    /// included, and a value that is not Unicode included — answers from the
    /// cassette at `path` through a [`ReplayTransport`] and ignores `inner`,
    /// so a typo can never record, and no value the variable can hold runs the
    /// host unchanged.
    ///
    /// # Errors
    ///
    /// [`CassetteError::RecordingWithoutTransport`] when `record` is asked
    /// for with no `inner`; whatever [`ReplayTransport::from_path`] refuses
    /// when the cassette cannot be read.
    pub fn from_env(
        path: impl AsRef<Path>,
        inner: Option<Arc<dyn HttpTransport>>,
    ) -> Result<Option<Arc<dyn HttpTransport>>, CassetteError> {
        Self::from_env_with(path, inner, CassetteOptions::default())
    }

    /// [`from_env`](Self::from_env) with the transport told `options`.
    ///
    /// The switch hands back an `Arc<dyn HttpTransport>`, so the transport it
    /// builds cannot be configured after the fact; the options come in here.
    /// `record` reads `max_response_bytes` and builds the recorder with
    /// [`with_max_response_bytes`](RecordingTransport::with_max_response_bytes)
    /// when it is set; `replay` reads `require_origin_match` and builds the
    /// replay with
    /// [`require_origin_match`](ReplayTransport::require_origin_match) when
    /// it is set; `off` ignores both.
    ///
    /// # Errors
    ///
    /// As [`from_env`](Self::from_env).
    pub fn from_env_with(
        path: impl AsRef<Path>,
        inner: Option<Arc<dyn HttpTransport>>,
        options: CassetteOptions,
    ) -> Result<Option<Arc<dyn HttpTransport>>, CassetteError> {
        match selected(std::env::var_os(MODE_ENV).as_deref()) {
            Selected::Off => Ok(None),
            Selected::Record => {
                let inner = inner.ok_or(CassetteError::RecordingWithoutTransport)?;
                let recording = RecordingTransport::to_file(inner, path)
                    .with_max_response_bytes(response_cap(options.max_response_bytes));
                Ok(Some(Arc::new(recording)))
            }
            Selected::Replay => {
                let replay = ReplayTransport::from_path(path)?;
                let replay = if options.require_origin_match {
                    replay.require_origin_match()
                } else {
                    replay
                };
                Ok(Some(Arc::new(replay)))
            }
        }
    }
}

/// What the recorder [`Cassette::from_env_with`] builds may be told.
///
/// The response cap is read in `record` mode — defaulting to
/// [`DEFAULT_MAX_RESPONSE_BYTES`] when unset — and the origin rule in
/// `replay`; `off` has nothing to configure. Start from `Default` and set
/// the fields — the struct is
/// `#[non_exhaustive]`, so later options arrive as fields rather than as new
/// constructors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CassetteOptions {
    /// Most response bytes one exchange may buffer for its recording.
    ///
    /// `None` — the default — leaves the switch's own cap in place,
    /// [`DEFAULT_MAX_RESPONSE_BYTES`]; `Some(cap)` replaces it, with a
    /// higher figure for responses larger than that or a tighter one for a
    /// host that wants the refusal sooner. Past the cap the exchange is
    /// refused like a binary body, the capture incomplete, so a cassette is
    /// never published with a truncated body standing in for the whole,
    /// while the live response reaches the caller untouched.
    /// The cap of [`RecordingTransport::with_max_response_bytes`]: it bounds
    /// one response, in bytes, never the session.
    pub max_response_bytes: Option<usize>,

    /// Whether replay holds every recorded origin to the request's.
    ///
    /// `false` — the default — keeps a single-host route portable, so a
    /// cassette replays wherever it is. `true` turns a request to a host
    /// the recording never spoke to into a miss, as
    /// [`ReplayTransport::require_origin_match`] does; read in `replay` mode
    /// only, and the previous recorder's absolute-key lookup gave the same
    /// check for free.
    pub require_origin_match: bool,
}

/// What a `LOOPCTL_CASSETTE` value asks for.
///
/// The three outcomes of [`selected`], which reads the variable as the
/// process holds it. [`Cassette::from_env`](Cassette::from_env) builds the
/// transport each one asks for, and only one of them reaches a network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Selected {
    /// Unset or empty: no cassette at all.
    ///
    /// The default. A host that never heard of cassettes runs unchanged, and
    /// whatever transport it already had is the one that gets installed.
    Off,

    /// `record`: wrap the inner transport and write the cassette on drop.
    ///
    /// The one value that reaches a network, so the one value that needs an
    /// inner transport to forward through. Without one it is refused.
    Record,

    /// Anything else, `replay` included: answer from the cassette.
    ///
    /// A typo lands here, and so does a value the process could not decode.
    /// Neither can record, and neither runs the host unchanged.
    Replay,
}

/// The mode `value` — the variable as the process holds it — selects.
///
/// Read as [`OsStr`], so a value that is not Unicode is a value like any other
/// and not an absence. It selects replay, exactly as a typo does, and a host
/// is never routed to its live carrier by bytes it could not decode.
fn selected(value: Option<&OsStr>) -> Selected {
    let Some(value) = value else {
        return Selected::Off;
    };
    match value.to_str() {
        Some("") => Selected::Off,
        Some("record") => Selected::Record,
        Some(_) | None => Selected::Replay,
    }
}

/// The message a miss fails the exchange with.
///
/// The request is spelled by its method, path, and query names, every query
/// value elided: the message ends up in a host's logs, and a value under a
/// name the scrubber does not know — or under one escaped more than once —
/// is a value all the same. The path is [`path_of`]'s, so no authority
/// userinfo reaches it either.
/// The kind comes first, so a log line names the rule before the request; the
/// cassette name closes it in square brackets.
fn miss_message(request: &TransportRequest, cassette_name: &str, miss: &Miss) -> String {
    let query = query_pairs(&request.url);
    let query_spelling = if query.is_empty() {
        String::new()
    } else {
        format!(
            "?{}",
            query
                .iter()
                .map(|(name, _)| format!("{name}=…"))
                .collect::<Vec<_>>()
                .join("&")
        )
    };
    format!(
        "cassette miss ({kind}): {method} {path}{query} [{cassette_name}] — {miss}",
        kind = miss_kind(miss),
        method = method_name(request.method),
        path = path_of(&request.url),
        query = query_spelling,
    )
}

/// The short name of a miss, for the first words of its message.
///
/// The [`Miss`] itself is spelled out after the request, so the kind stays
/// short enough to grep for.
/// One kind per way a request can miss, including running out of a
/// sequential replay's recorded matches.
fn miss_kind(miss: &Miss) -> &'static str {
    match miss {
        Miss::NoRoute => "no route",
        Miss::QueryMismatch { .. } => "query mismatch",
        Miss::HeaderMissing(_) => "header missing",
        Miss::HeaderMismatch { .. } => "header mismatch",
        Miss::BodyMismatch { .. } => "body mismatch",
        Miss::BinaryBody => "binary body",
        Miss::SequenceExhausted { .. } => "sequence exhausted",
    }
}

/// The request's kept head, as the scrub policy records it.
///
/// Method, path, scrubbed query, and allowlisted headers, with the body left
/// for the recording to fill in.
/// A recording transport keeps it when the request is forwarded, so the live
/// request is read and never rewritten.
fn kept_head(request: &TransportRequest) -> WhenSpec {
    let query = scrubbed_query(&request.url);
    let headers = keep_request_headers(&request.headers);
    WhenSpec {
        method: Some(method_name(request.method).to_string()),
        path: Some(path_of(&request.url).to_string()),
        origin: origin_of(&request.url),
        query_param: (!query.is_empty()).then_some(query),
        header: (!headers.is_empty()).then_some(headers),
        body: None,
        body_base64: None,
    }
}

/// The `provider/scenario` a cassette at `path` is named by.
///
/// From its directory and stem, the way [`CassetteFile::read`] reads the
/// provider; a file with no directory is named by its stem alone.
/// The name is what a miss reports.
fn cassette_name(path: &Path) -> String {
    let scenario = path
        .file_stem()
        .map_or_else(Default::default, |stem| stem.to_string_lossy().into_owned());
    let provider = directory_provider(path);
    if provider.is_empty() {
        scenario
    } else {
        format!("{provider}/{scenario}")
    }
}

impl fmt::Display for ReplayTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cassette-replay({})", self.cassette_name)
    }
}

impl fmt::Display for RecordingTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.flush.path {
            Some(path) => write!(f, "cassette-record({})", path.display()),
            None => write!(f, "cassette-record"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn a_secrets_refusal_is_announced_without_the_matched_values() {
        let findings = vec![
            "OpenAI-style key present (sk-abcdefghijklmnopqrstuvwxyz0123)".to_string(),
            "bearer token present".to_string(),
        ];
        let summary = refusal_summary(&CassetteError::Secrets(findings));
        assert!(
            !summary.contains("sk-abcdef"),
            "a matched value never reaches the log: {summary}"
        );
        assert!(
            summary.contains("2 finding(s)"),
            "the count does: {summary}"
        );
        let other = refusal_summary(&CassetteError::BinaryBody);
        assert_eq!(
            other,
            CassetteError::BinaryBody.to_string(),
            "every other refusal reads as it does for a caller"
        );
    }

    #[test]
    fn a_mid_body_failure_notice_carries_no_carrier_error_text() {
        assert!(
            MID_BODY_FAILURE_NOTICE.contains("was not recorded")
                && !MID_BODY_FAILURE_NOTICE.contains('{'),
            "the notice says an exchange went unrecorded and has no slot for the carrier's error: {MID_BODY_FAILURE_NOTICE}"
        );
    }

    #[test]
    fn a_response_limit_notice_names_the_limit_and_no_request_detail() {
        assert!(
            RESPONSE_LIMIT_NOTICE.contains("was not recorded")
                && RESPONSE_LIMIT_NOTICE.contains("recording limit")
                && !RESPONSE_LIMIT_NOTICE.contains('{'),
            "the notice says an exchange went unrecorded at the recording limit and has no slot for anything the host sent: {RESPONSE_LIMIT_NOTICE}"
        );
    }

    #[test]
    fn an_undecodable_switch_value_selects_replay_like_any_other_unrecognized_value() {
        use std::ffi::{OsStr, OsString};
        assert_eq!(selected(None), Selected::Off, "unset is no cassette");
        assert_eq!(
            selected(Some(OsStr::new(""))),
            Selected::Off,
            "empty reads as unset"
        );
        assert_eq!(selected(Some(OsStr::new("record"))), Selected::Record);
        assert_eq!(selected(Some(OsStr::new("replay"))), Selected::Replay);
        assert_eq!(
            selected(Some(OsStr::new("replai"))),
            Selected::Replay,
            "a typo replays"
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let bytes = OsString::from_vec(vec![b'r', 0xFF]);
            assert_eq!(
                selected(Some(bytes.as_os_str())),
                Selected::Replay,
                "a value the process could not decode is a value, not an absence: it never routes a host to its live carrier"
            );
        }
    }

    /// A stderr that refuses every write, the way a closed pipe does.
    struct Refusing;

    impl std::io::Write for Refusing {
        fn write(&mut self, _bytes: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("stderr is closed"))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::other("stderr is closed"))
        }
    }

    #[test]
    fn the_switch_records_under_the_default_cap_unless_the_host_set_one() {
        assert_eq!(
            response_cap(None),
            DEFAULT_MAX_RESPONSE_BYTES,
            "a host that turned the switch on and set nothing gets the generous default, not an unbounded buffer"
        );
        assert_eq!(
            DEFAULT_MAX_RESPONSE_BYTES,
            64 * 1024 * 1024,
            "the default is 64 MiB, beside the bound both cassette readers share"
        );
        assert_eq!(
            response_cap(Some(1)),
            1,
            "a host's tighter figure is honoured"
        );
        assert_eq!(
            response_cap(Some(usize::MAX)),
            usize::MAX,
            "and so is a host's effectively unbounded one"
        );
    }

    #[test]
    fn a_diagnostic_never_panics_when_stderr_refuses_it() {
        announce_to(
            &mut Refusing,
            format_args!("cassette: {MID_BODY_FAILURE_NOTICE}"),
        );
        let mut heard = Vec::new();
        announce_to(
            &mut heard,
            format_args!(
                "cassette: {}",
                refusal_summary(&CassetteError::Secrets(vec![
                    "OpenAI-style key present (sk-abcdefghijklmnopqrstuvwxyz0123)".to_string(),
                ]))
            ),
        );
        let heard = String::from_utf8(heard).expect("the notice is text");
        assert!(
            heard.ends_with('\n') && heard.contains("1 finding(s)") && !heard.contains("sk-abcdef"),
            "a stderr that listens hears the notice, redacted, one line: {heard}"
        );
    }

    #[test]
    fn the_earlier_cassette_is_retired_only_when_there_is_one_to_remove() {
        let secrets = CassetteError::Secrets(vec!["bearer token present".to_string()]);
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let path = directory.path().join("openai").join("earlier.yaml");
        std::fs::create_dir_all(path.parent().expect("the path has a directory"))
            .expect("the provider directory creates");
        assert!(
            matches!(
                retire_earlier(&path, &secrets, &Attempt::unclaimed(&path)),
                Earlier::Absent
            ),
            "nothing there: nothing to remove, and the notice says so"
        );
        Recorder::new("openai")
            .write(&path)
            .expect("the earlier cassette writes");
        assert!(
            matches!(
                retire_earlier(&path, &secrets, &Attempt::unclaimed(&path)),
                Earlier::Removed
            ),
            "a secrets refusal removes a cassette there"
        );
        assert!(!path.exists());
        std::fs::write(&path, "not a cassette: a note the host keeps here")
            .expect("an unrelated file writes");
        assert!(
            matches!(
                retire_earlier(&path, &secrets, &Attempt::unclaimed(&path)),
                Earlier::Unrecognized
            ),
            "a file that is no cassette is not this run's to retire, whatever the refusal was"
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("the unrelated file still reads"),
            "not a cassette: a note the host keeps here",
            "and it is still there, untouched"
        );
        std::fs::remove_file(&path).expect("the note goes, for the next entry");
        std::fs::create_dir(&path).expect("a directory stands in for an entry that is no cassette");
        assert!(
            matches!(
                retire_earlier(&path, &secrets, &Attempt::unclaimed(&path)),
                Earlier::Unrecognized
            ),
            "an entry that does not read as a cassette is left alone, not unlinked"
        );
        std::fs::remove_dir(&path).expect("the directory goes");
        #[cfg(unix)]
        {
            let socket = std::os::unix::net::UnixListener::bind(&path)
                .expect("a socket stands in for an entry that is not a regular file");
            assert!(
                matches!(
                    retire_earlier(&path, &secrets, &Attempt::unclaimed(&path)),
                    Earlier::Unrecognized
                ),
                "an entry that is not a regular file is left alone before it is ever opened, so nothing blocks the teardown"
            );
            drop(socket);
            std::fs::remove_file(&path).expect("the socket goes");
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            Recorder::new("openai")
                .write(&path)
                .expect("a cassette writes");
            let parent = path.parent().expect("the path has a directory");
            std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o555))
                .expect("the directory goes read-only");
            let outcome = retire_earlier(&path, &secrets, &Attempt::unclaimed(&path));
            std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o755))
                .expect("the directory is writable again");
            // A process with DAC override may unlink in a read-only directory,
            // and then the removal did happen; the outcome must agree with the
            // file's state either way.
            match outcome {
                Earlier::Kept(_) => assert!(
                    path.exists(),
                    "a removal that fails leaves the thing that could not be removed in place"
                ),
                Earlier::Removed => assert!(
                    !path.exists(),
                    "a removal that succeeds, as it does for a privileged process, leaves nothing behind"
                ),
                other => panic!("unexpected retirement outcome: {other}"),
            }
        }
        assert!(
            Earlier::Absent
                .to_string()
                .contains("no cassette was there")
        );
        assert!(Earlier::Removed.to_string().contains("was removed"));
        assert!(
            Earlier::Stale
                .to_string()
                .contains("moved aside as a stale one"),
            "the notice names the move, so nobody believes the cassette was deleted"
        );
        assert!(
            Earlier::Unrecognized
                .to_string()
                .contains("does not read as a cassette")
        );
        assert!(
            Earlier::Kept(std::io::Error::other("x"))
                .to_string()
                .contains("could not be removed (x) and may replay")
        );
        assert!(
            Earlier::Oversized
                .to_string()
                .contains("may replay as this run's"),
            "a file past the bound may be a stale cassette, and the notice says so"
        );
    }

    /// Pad the cassette at `path` with a YAML comment to `len` bytes.
    fn pad_with_a_comment(path: &Path, len: u64) {
        let have = std::fs::metadata(path)
            .expect("the cassette is there")
            .len();
        let mut remaining = len
            .checked_sub(have)
            .and_then(|remaining| remaining.checked_sub(3))
            .expect("a comment needs its newline, hash and space");
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(path)
            .expect("the cassette appends");
        file.write_all(b"\n# ").expect("the comment starts");
        let chunk = vec![b'x'; 1 << 20];
        while remaining > 0 {
            let take = remaining.min(chunk.len() as u64);
            let bytes = usize::try_from(take).expect("a chunk fits the address space");
            file.write_all(&chunk[..bytes]).expect("the comment grows");
            remaining = remaining.saturating_sub(take);
        }
    }

    fn retirement_request() -> TransportRequest {
        TransportRequest {
            method: crate::transport::Method::Post,
            url: "https://api.openai.com/v1/chat/completions".to_string(),
            headers: vec![
                crate::transport::Header::new("content-type", "application/json"),
                crate::transport::Header::new("accept", "*/*"),
            ],
            body: b"{}".to_vec(),
            deadline: None,
        }
    }

    fn artifacts(directory: &Path, scenario: &str, kind: &str) -> Vec<std::path::PathBuf> {
        let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(directory)
            .expect("the directory lists")
            .map(|entry| entry.expect("each entry reads").path())
            .filter(|path| {
                path.to_string_lossy()
                    .contains(&format!("{scenario}.{kind}."))
            })
            .collect();
        found.sort();
        found
    }

    #[test]
    fn a_restored_fixture_stamped_like_a_stale_copy_is_still_retired() {
        // A fixture put back over the destination by a
        // metadata-preserving copy carries the very millisecond its
        // moved-aside copy carries. The attempt's stamp cannot be derived
        // from that alone: the retirement's target would exist, the
        // move-aside would be refused, and the old cassette would sit at
        // the active name, replayable. The stamp is allocated over both
        // artifacts instead, so the destination is retired under the next
        // free one and the earlier attempt's copy is untouched.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let path = directory.path().join("openai").join("restored.yaml");
        let parent = path
            .parent()
            .expect("the path has a directory")
            .to_path_buf();
        std::fs::create_dir_all(&parent).expect("the provider directory creates");
        let restored = Recorder::new("openai");
        restored
            .record(&retirement_request(), 200, &[], b"yesterday's answer")
            .expect("the restored fixture's exchange records");
        restored.write(&path).expect("the restored fixture writes");
        let original = std::fs::read(&path).expect("the fixture reads");
        let stamp = Attempt::unclaimed(&path);
        let earlier_copy = artifact_path(&path, Artifact::Stale, &stamp)
            .expect("the destination names an artifact");
        std::fs::write(&earlier_copy, b"an earlier attempt's stale copy")
            .expect("the earlier attempt's copy writes");

        let session = Recorder::new("openai");
        session
            .record(&retirement_request(), 200, &[], b"today's answer")
            .expect("today's exchange records");
        session.refuse_exchange();
        let (result, retired) = session.write_or_retire(&path, |error, refused_path, attempt| {
            (retire_earlier(&path, error, attempt), refused_path)
        });
        assert!(result.is_err(), "the incomplete capture is still refused");
        let (outcome, refused_path) = retired.expect("the recorder ran the retirement");
        assert!(
            matches!(outcome, Earlier::Stale),
            "the restored fixture is moved aside, not left where it replays: {outcome}"
        );
        assert!(
            !path.exists(),
            "replay misses under the destination's own name"
        );
        assert_eq!(
            std::fs::read(&earlier_copy).expect("the first attempt's copy reads"),
            b"an earlier attempt's stale copy",
            "the earlier attempt's stale copy is not overwritten"
        );
        let moved = artifacts(&parent, "restored", "stale");
        assert_eq!(
            moved.len(),
            2,
            "the restored fixture sits beside the earlier copy: {moved:?}"
        );
        let fresh: Vec<_> = moved
            .iter()
            .filter(|candidate| **candidate != earlier_copy)
            .collect();
        assert_eq!(fresh.len(), 1, "one new stale copy: {moved:?}");
        assert_eq!(
            std::fs::read(fresh[0]).expect("the new stale copy reads"),
            original,
            "and it is the fixture that was at the destination, byte for byte"
        );
        let account = refused_path.expect("the refused account is written");
        let account_stamp = account
            .to_string_lossy()
            .split(".refused.")
            .nth(1)
            .and_then(|rest| rest.strip_suffix(".yaml").map(str::to_string))
            .expect("the account carries an attempt stamp");
        assert!(
            fresh[0]
                .to_string_lossy()
                .contains(&format!(".stale.{account_stamp}.yaml")),
            "the stale copy and the refused account still name one attempt: {} vs {}",
            fresh[0].display(),
            account.display()
        );
    }

    #[test]
    fn a_fixture_that_carries_a_secret_is_removed_rather_than_kept_aside() {
        // The fixture at the destination may be one the host supplied by
        // other means and never passed the checked writer, so the move-aside
        // scans the text it would keep: what a secret carried is the one
        // thing that must not stay readable on disk. A fixture the scanner
        // refuses is removed the way a secrets refusal removes one, and the
        // notice says so rather than claiming a stale copy was kept.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let path = directory.path().join("openai").join("secret.yaml");
        let parent = path
            .parent()
            .expect("the path has a directory")
            .to_path_buf();
        std::fs::create_dir_all(&parent).expect("the provider directory creates");
        let earlier = Recorder::new("openai");
        earlier
            .record(&retirement_request(), 200, &[], b"a clean answer")
            .expect("the earlier exchange records");
        earlier.write(&path).expect("the clean cassette writes");
        let text = std::fs::read_to_string(&path).expect("the cassette reads");
        let leaked = text.replace("a clean answer", "Bearer abc.def.ghi");
        assert_ne!(text, leaked, "the fixture carries what the scanner hunts");
        std::fs::write(&path, leaked).expect("the host's own fixture writes");

        let lost = CassetteError::IncompleteCapture { refused: 1 };
        let outcome = retire_earlier(&path, &lost, &Attempt::unclaimed(&path));
        assert!(
            matches!(outcome, Earlier::RemovedAsSecret),
            "a secret-bearing fixture is removed, not kept: {outcome}"
        );
        assert!(!path.exists(), "and nothing of it stays at the destination");
        assert!(
            artifacts(&parent, "secret", "stale").is_empty(),
            "no stale copy of it is kept aside: {:?}",
            artifacts(&parent, "secret", "stale")
        );
        assert!(
            format!("{outcome}").contains("secret"),
            "the notice says why it was removed rather than kept: {outcome}"
        );

        let clean = Recorder::new("openai");
        clean
            .record(&retirement_request(), 200, &[], b"an ordinary fixture")
            .expect("an ordinary exchange records");
        clean.write(&path).expect("an ordinary fixture writes");
        let moved = retire_earlier(&path, &lost, &Attempt::unclaimed(&path));
        assert!(
            matches!(moved, Earlier::Stale),
            "the control: a fixture the scanner passes is still kept"
        );
        assert_eq!(
            artifacts(&parent, "secret", "stale").len(),
            1,
            "as a stale copy beside the destination"
        );
    }

    #[test]
    fn a_destination_whose_recovery_name_will_not_fit_is_removed_instead() {
        // A stem already near the filesystem's name limit has no room for
        // `.stale.<attempt>.yaml`: the rename cannot happen at all. Leaving
        // the fixture where it is would be the one outcome the retirement
        // exists to prevent — it would replay as this run's — so a move
        // that fails falls back to the removal rule the secrets refusal
        // uses, and the notice says the cassette was removed.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let parent = directory.path().join("openai");
        std::fs::create_dir_all(&parent).expect("the provider directory creates");
        let stem = "s".repeat(240);
        let path = parent.join(format!("{stem}.yaml"));
        Recorder::new("openai")
            .write(&path)
            .expect("the long-named cassette writes");
        let attempt = Attempt::unclaimed(&path);
        let target =
            artifact_path(&path, Artifact::Stale, &attempt).expect("the destination has a stem");
        assert!(
            std::fs::symlink_metadata(&target).is_err(),
            "the filesystem cannot represent the recovery name: {}",
            target.display()
        );

        let lost = CassetteError::IncompleteCapture { refused: 1 };
        let outcome = retire_earlier(&path, &lost, &attempt);
        assert!(
            matches!(outcome, Earlier::Removed),
            "a move that cannot happen removes the fixture: {outcome}"
        );
        assert!(
            !path.exists(),
            "so the destination does not replay as this run's"
        );
        assert!(
            format!("{outcome}").contains("removed"),
            "and the notice says it was removed, not kept: {outcome}"
        );
    }

    #[test]
    fn a_non_secret_refusal_moves_the_earlier_cassette_aside_and_records_the_refused_capture() {
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let path = directory.path().join("openai").join("session.yaml");
        let parent = path
            .parent()
            .expect("the path has a directory")
            .to_path_buf();
        std::fs::create_dir_all(&parent).expect("the provider directory creates");
        let earlier = Recorder::new("openai");
        earlier
            .record(&retirement_request(), 200, &[], b"yesterday's answer")
            .expect("the earlier exchange records");
        earlier.write(&path).expect("the earlier cassette writes");
        let original = std::fs::read(&path).expect("the earlier cassette reads");

        let lost = CassetteError::IncompleteCapture { refused: 1 };
        assert!(
            matches!(
                retire_earlier(&path, &lost, &Attempt::unclaimed(&path)),
                Earlier::Stale
            ),
            "a lost exchange moves the cassette aside rather than deleting it"
        );
        assert!(!path.exists(), "and replay still misses under its own name");
        let stale = artifacts(&parent, "session", "stale");
        assert_eq!(
            stale.len(),
            1,
            "one stale copy, named for the attempt: {stale:?}"
        );
        assert!(
            stale[0].to_string_lossy().contains(".stale.")
                && stale[0].to_string_lossy().ends_with(".yaml"),
            "under the stem, with the attempt stamp: {}",
            stale[0].display()
        );
        assert_eq!(
            std::fs::read(&stale[0]).expect("the stale cassette reads"),
            original,
            "yesterday's fixture survives a transient error, byte for byte"
        );
        assert!(
            CassetteFile::read(&stale[0]).is_ok(),
            "under its stem, as the cassette it is"
        );
        assert!(
            artifacts(&parent, "session", "refused").is_empty(),
            "the retirement alone writes no capture"
        );

        std::fs::rename(&stale[0], &path)
            .expect("the stale copy stands in as the earlier cassette again");
        let session = Recorder::new("openai");
        session
            .record(&retirement_request(), 200, &[], b"today's answer")
            .expect("today's exchange records");
        session.refuse_exchange();
        let (result, retired) = session.write_or_retire(&path, |error, refused_path, attempt| {
            (
                retire_earlier(&path, error, attempt),
                refused_path.expect("the recorder wrote the refused capture"),
            )
        });
        assert!(result.is_err(), "the incomplete capture is still refused");
        let (outcome, refused_path) = retired.expect("the recorder retired the earlier cassette");
        assert!(matches!(outcome, Earlier::Stale));
        let refused_read = CassetteFile::read(&refused_path)
            .expect_err("the account is marked as one, and no reader takes it for a cassette");
        assert!(
            matches!(
                &refused_read,
                CassetteError::IncompleteCapture { refused: 1 }
            ),
            "refused by name, with the count the account was written for: {refused_read:?}"
        );
        let account = std::fs::read_to_string(&refused_path).expect("the account reads");
        assert!(
            account.contains("today's answer"),
            "and the account of what the session saw is still in it: {account}"
        );
        let stamp = refused_path
            .to_string_lossy()
            .split(".refused.")
            .nth(1)
            .and_then(|rest| rest.strip_suffix(".yaml").map(str::to_string))
            .expect("the account carries an attempt stamp");
        let stale = artifacts(&parent, "session", "stale");
        assert_eq!(stale.len(), 1);
        assert!(
            stale[0]
                .to_string_lossy()
                .contains(&format!(".stale.{stamp}.yaml")),
            "the stale copy and the refused account name the same attempt: {} vs {}",
            stale[0].display(),
            refused_path.display()
        );

        // A retry against the same destination after a new fixture published:
        // the first attempt's account and stale copy both survive, the second
        // writes its own, and the names alone tell the attempts apart.
        std::fs::remove_file(&stale[0]).expect("the first stale copy goes");
        std::fs::write(&path, &original).expect("a new fixture publishes under the name");
        let retry = Recorder::new("openai");
        retry
            .record(&retirement_request(), 200, &[], b"the retry's answer")
            .expect("the retry's exchange records");
        retry.refuse_exchange();
        let (result, retired) = retry.write_or_retire(&path, |error, refused_path, attempt| {
            (retire_earlier(&path, error, attempt), refused_path)
        });
        assert!(result.is_err());
        let (_, retry_path) = retired.expect("the retry retired");
        let retry_path = retry_path.expect("the retry wrote its account");
        assert!(
            retry_path.exists(),
            "and the first attempt's account is untouched: {retry_path:?}"
        );
        assert!(
            refused_path.exists(),
            "the first account survived the retry: {refused_path:?}"
        );
        assert_ne!(
            refused_path, retry_path,
            "each attempt writes its own account, stamped for the fixture it acted on"
        );
        let accounts = artifacts(&parent, "session", "refused");
        assert_eq!(
            accounts.len(),
            2,
            "two attempts, two accounts: {accounts:?}"
        );
        let stale = artifacts(&parent, "session", "stale");
        assert_eq!(stale.len(), 1, "the second stale copy: {stale:?}");
        for artifact in accounts.iter().chain(stale.iter()) {
            std::fs::remove_file(artifact).expect("the artifact goes");
        }

        let flagged = Recorder::new("openai");
        flagged
            .record(&retirement_request(), 200, &[], b"Bearer abc.def.ghi")
            .expect("the flagged exchange records");
        let (result, retired) = flagged.write_or_retire(&path, |error, refused_path, attempt| {
            (retire_earlier(&path, error, attempt), refused_path)
        });
        let error = result.expect_err("a secrets refusal refuses the write");
        assert!(matches!(error, CassetteError::Secrets(_)), "{error:?}");
        let (outcome, refused_path) = retired.expect("the recorder retired");
        assert!(
            refused_path.is_none(),
            "a secrets refusal leaves no capture on disk, findings or no findings"
        );
        let _ = outcome;
        assert_eq!(
            artifacts(&parent, "session", "refused").len(),
            0,
            "and no file that recorded the secret is written beside the destination"
        );
    }

    #[test]
    fn a_refused_capture_that_carries_a_secret_writes_no_account() {
        // The sidecar is the account of a refused session, and the scrub
        // keeps body text — so a response that carries a credential would
        // land in it when the real write never reached its scan: a lost
        // exchange refuses the capture before `scanned_yaml` runs. The
        // account is scanned the way a publication is, and one that trips
        // the scan is not written at all.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let path = directory.path().join("openai").join("secret.yaml");
        std::fs::create_dir_all(path.parent().expect("the path has a directory"))
            .expect("the provider directory creates");
        let session = Recorder::new("openai");
        session
            .record(
                &retirement_request(),
                200,
                &[],
                b"the server echoed: sk-abcdefghijklmnopqrstuvwxyz0123",
            )
            .expect("the exchange with the credential records");
        session.refuse_exchange();
        let (result, retired) = session.write_or_retire(&path, |error, refused_path, attempt| {
            (retire_earlier(&path, error, attempt), refused_path)
        });
        assert!(
            matches!(result, Err(CassetteError::IncompleteCapture { refused: 1 })),
            "the capture is incomplete, so the write is refused before any scan would run"
        );
        let (_, refused_path) = retired.expect("the recorder ran the retirement");
        assert!(
            refused_path.is_none(),
            "and no account is written for a capture whose text carries a secret"
        );
        let account = path.with_file_name("secret.refused.yaml");
        assert!(
            !account.exists(),
            "nothing lands on disk for a secret-bearing capture, findings or no findings"
        );
        let clean = Recorder::new("openai");
        clean
            .record(&retirement_request(), 200, &[], b"a clean answer")
            .expect("a clean exchange records");
        clean.refuse_exchange();
        let (result, retired) = clean.write_or_retire(&path, |error, refused_path, attempt| {
            (retire_earlier(&path, error, attempt), refused_path)
        });
        assert!(result.is_err());
        let (_, refused_path) = retired.expect("the recorder ran the retirement");
        assert!(
            refused_path.is_some_and(|written| written.exists()),
            "the control: a clean incomplete capture still writes its account"
        );
    }

    #[test]
    fn an_oversized_file_at_the_destination_is_left_unread() {
        let secrets = CassetteError::Secrets(vec!["bearer token present".to_string()]);
        // The retirement reads a destination only to decide whether it is a
        // cassette, and never past the bound: a cassette padded with a
        // comment to a byte past it is left in place and named as too large,
        // though it would read as one. At exactly the bound the file is read
        // — a file of NUL bytes there is no cassette, and is left as one
        // rather than as oversized — so the bound is the limit and not less.
        // A teardown reads a destination no further than the bound.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let path = directory.path().join("openai").join("oversized.yaml");
        std::fs::create_dir_all(path.parent().expect("the path has a directory"))
            .expect("the provider directory creates");
        Recorder::new("openai")
            .write(&path)
            .expect("the earlier cassette writes");
        pad_with_a_comment(&path, RETIRE_READ_LIMIT + 1);
        assert!(
            matches!(
                retire_earlier(&path, &secrets, &Attempt::unclaimed(&path)),
                Earlier::Oversized
            ),
            "a file past the bound is left alone, whatever it is"
        );
        assert_eq!(
            std::fs::metadata(&path).expect("it is still there").len(),
            RETIRE_READ_LIMIT + 1,
            "and untouched"
        );
        std::fs::write(&path, b"not a cassette").expect("a fresh file writes");
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("the file opens")
            .set_len(RETIRE_READ_LIMIT)
            .expect("the file grows to the bound");
        assert!(
            matches!(
                retire_earlier(&path, &secrets, &Attempt::unclaimed(&path)),
                Earlier::Unrecognized
            ),
            "at the bound it is read, and what is no cassette is left as one, not as oversized"
        );
        assert!(path.exists());
    }
}
