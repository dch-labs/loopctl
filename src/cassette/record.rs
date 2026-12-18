//! Record: collect exchanges into a cassette and write it safely.
//!
//! [`Recorder`] takes each exchange as the transport saw it — the request as
//! sent, the status, the response headers, and the response body as read —
//! and keeps what the scrub policy allows: the request allowlist by value,
//! sensitive query values as [`CASSETTE_KEY`](crate::cassette::CASSETTE_KEY),
//! the response allowlist, and text bodies. [`finish`](Recorder::finish)
//! scrubs the whole set (generated ids become placeholders across the file)
//! into a [`CassetteFile`]; [`write`](Recorder::write) refuses a cassette
//! whose text carries a secret and otherwise writes atomically, so a failed
//! or refused write leaves no half file behind.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::error::recover_guard;
use crate::transport::{Header, TransportRequest};

use super::format::{
    CassetteError, CassetteFile, FORMAT_VERSION, Interaction, Pair, ThenSpec, WhenSpec,
};
use super::replay::method_name;
use super::scrub::{
    keep_request_headers, keep_response_header_pairs, path_of, scan_for_secrets, scrub,
    scrubbed_query,
};

/// A cassette under construction.
///
/// Exchanges are recorded in the order they were served; the recorder never
/// reads a credential and never writes until asked to.
/// The transport-facing entry, `record_exchange`, takes the parts a
/// recording transport kept, so a live exchange is never rewritten to be
/// recorded.
#[derive(Debug)]
pub struct Recorder {
    /// The provider the exchanges are recorded against.
    ///
    /// Names the wire dialect, and selects the contract headers a replay of the
    /// finished cassette asserts by presence.
    /// It is read from the directory the cassette will sit in, so a recording
    /// and its replay agree.
    provider: String,
    /// The exchanges so far, in order.
    ///
    /// Unscrubbed as recorded; [`finish`](Recorder::finish) scrubs the set into
    /// a
    /// file. Shared behind a mutex so a transport can record from the task that
    /// served the exchange.
    interactions: Mutex<Vec<Interaction>>,

    /// Held by [`write`](Self::write) for its whole duration.
    ///
    /// One recorder can have two writers — a host publishing through the
    /// handle while a `to_file` transport's drop publishes the same path — and
    /// both stage into one sibling file. Under this lock they take turns, so
    /// they never share the staging file and never commit out of order: the
    /// snapshot is taken under the lock too, and the recorder only grows, so
    /// the last writer to take it publishes the fullest cassette.
    publishing: Mutex<()>,
}

impl Recorder {
    /// A recorder for `provider`'s wire, with nothing recorded yet.
    ///
    /// Recording is the caller's act: nothing is read or written until
    /// [`record`](Self::record) and [`write`](Self::write) are called.
    /// The provider is kept for the finished file's header.
    #[must_use]
    pub fn new(provider: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            interactions: Mutex::new(Vec::new()),
            publishing: Mutex::new(()),
        }
    }

    /// Record one exchange: `request` as sent, answered with `status`,
    /// `response_headers`, and `body` as read.
    ///
    /// Keeps what the scrub policy allows — the request allowlist by value,
    /// the query with sensitive values replaced, the response allowlist —
    /// and both bodies as text when they are text. A provider's contract
    /// header (its credential or version header) is never kept: a credential
    /// never enters a cassette, and replay asserts the header's presence,
    /// not its value.
    ///
    /// # Errors
    ///
    /// [`CassetteError::BinaryBody`] when either body is not UTF-8 text: the
    /// format carries text bodies only, and a binary exchange is refused
    /// rather than recorded without its body. Nothing is recorded for the
    /// exchange in that case.
    pub fn record(
        &self,
        request: &TransportRequest,
        status: u16,
        response_headers: &[Header],
        body: &[u8],
    ) -> Result<(), CassetteError> {
        let query = scrubbed_query(&request.url);
        let headers = keep_request_headers(&request.headers);
        let response_headers = keep_response_header_pairs(response_headers);
        self.record_exchange(
            WhenSpec {
                method: Some(method_name(request.method).to_string()),
                path: Some(path_of(&request.url).to_string()),
                query_param: (!query.is_empty()).then_some(query),
                header: (!headers.is_empty()).then_some(headers),
                body: None,
                body_base64: None,
            },
            &request.body,
            status,
            &response_headers,
            body,
        )
    }

    /// Record one exchange from its already-kept parts: the request's `when`
    /// with its body still to read, and the response as read.
    ///
    /// The transport-facing entry, for a recording transport that scrubbed the
    /// request head when it forwarded and holds the body as it was read back.
    ///
    /// # Errors
    ///
    /// [`CassetteError::BinaryBody`] when either body is not UTF-8 text;
    /// nothing is recorded for the exchange in that case.
    pub(crate) fn record_exchange(
        &self,
        mut when: WhenSpec,
        request_body: &[u8],
        status: u16,
        response_headers: &[Pair],
        body: &[u8],
    ) -> Result<(), CassetteError> {
        when.body = text_or_binary(request_body)?;
        let response_body = text_or_binary(body)?;
        let interaction = Interaction {
            when,
            then: ThenSpec {
                status: Some(status),
                header: (!response_headers.is_empty()).then_some(response_headers.to_vec()),
                body: response_body,
                body_base64: None,
            },
        };
        recover_guard(self.interactions.lock()).push(interaction);
        Ok(())
    }

    /// Whether nothing has been recorded.
    ///
    /// The drop-time writer consults it, so a session that never reached the
    /// provider writes no empty cassette.
    /// It answers before any scrub, so an exchange the recorder will later
    /// refuse still counts as recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        recover_guard(self.interactions.lock()).is_empty()
    }

    /// The cassette so far, scrubbed: credentials dropped or replaced,
    /// generated ids renamed to placeholders across the whole file, and the
    /// provider named for whoever replays it.
    ///
    /// Scrubbing happens here rather than per exchange because the id renames
    /// must be consistent across the whole file; the recorder holds the raw
    /// exchanges until then.
    /// The recorder itself is left as it was, so a host can finish more than
    /// once.
    #[must_use]
    pub fn finish(&self) -> CassetteFile {
        let mut interactions = recover_guard(self.interactions.lock()).clone();
        scrub(&mut interactions);
        CassetteFile {
            version: FORMAT_VERSION,
            provider: self.provider.clone(),
            interactions,
        }
    }

    /// Write the cassette so far to `path`, atomically.
    ///
    /// The scrubbed text is scanned first: a cassette that carries what must
    /// never be committed is refused with the findings and nothing is
    /// written. Otherwise the text lands in a sibling temporary file that is
    /// renamed over `path`, so a reader never sees a partial cassette and a
    /// failed write leaves the previous file as it was.
    /// Writes through one recorder take turns, so a host's own write and a
    /// transport's drop-time write to the same path never share the staging
    /// file nor publish out of order: whichever takes the lock last carries
    /// every exchange recorded before it.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Secrets`] when the scrubbed text still carries a
    /// secret; [`CassetteError::Parse`] when it does not serialize;
    /// [`CassetteError::Io`] when the directory, the temporary file, or the
    /// rename fails.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), CassetteError> {
        let _turn = recover_guard(self.publishing.lock());
        let path = path.as_ref();
        let yaml = self.finish().to_yaml()?;
        let violations = scan_for_secrets(&yaml);
        if !violations.is_empty() {
            return Err(CassetteError::Secrets(violations));
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let temporary = temporary_sibling(path);
        std::fs::write(&temporary, yaml)?;
        if let Err(error) = std::fs::rename(&temporary, path) {
            let _unused = std::fs::remove_file(&temporary);
            return Err(error.into());
        }
        Ok(())
    }
}

/// `bytes` as the text a cassette keeps: `Some` for non-empty UTF-8, `None`
/// for an empty body.
///
/// An empty body is `None`, the format's spelling for no body at all.
/// Text is kept verbatim, placeholders and all; the scrub's renames happen at
/// [`finish`](Recorder::finish).
///
/// # Errors
///
/// [`CassetteError::BinaryBody`] when the bytes are not UTF-8.
fn text_or_binary(bytes: &[u8]) -> Result<Option<String>, CassetteError> {
    if bytes.is_empty() {
        return Ok(None);
    }
    std::str::from_utf8(bytes)
        .map(|text| Some(text.to_string()))
        .map_err(|_| CassetteError::BinaryBody)
}

/// The temporary file [`Recorder::write`] stages a cassette in.
///
/// A hidden sibling of `path`, so the rename that publishes it stays on one
/// filesystem and a reader never sees a partial cassette.
/// A failed rename removes it again.
fn temporary_sibling(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map_or_else(Default::default, |name| name.to_string_lossy().into_owned());
    path.with_file_name(format!(".{name}.tmp"))
}
