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

use super::format::{CassetteError, CassetteFile, FORMAT_VERSION, Interaction, ThenSpec, WhenSpec};
use super::replay::method_name;
use super::scrub::{
    keep_request_headers, keep_response_header_pairs, path_of, scan_for_secrets, scrub,
    scrubbed_query,
};

/// A cassette under construction.
///
/// Exchanges are recorded in the order they were served; the recorder never
/// reads a credential and never writes until asked to.
#[derive(Debug)]
pub struct Recorder {
    /// The provider the exchanges are recorded against.
    ///
    /// Names the wire dialect, and selects the contract headers a replay of the
    /// finished cassette asserts by presence.
    provider: String,
    /// The exchanges so far, in order.
    ///
    /// Unscrubbed as recorded; [`finish`](Recorder::finish) scrubs the set into a
    /// file. Shared behind a mutex so a transport can record from the task that
    /// served the exchange.
    interactions: Mutex<Vec<Interaction>>,
}

impl Recorder {
    /// A recorder for `provider`'s wire, with nothing recorded yet.
    ///
    /// Recording is the caller's act: nothing is read or written until
    /// [`record`](Self::record) and [`write`](Self::write) are called.
    #[must_use]
    pub fn new(provider: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            interactions: Mutex::new(Vec::new()),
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
        let request_body = text_or_binary(&request.body)?;
        let response_body = text_or_binary(body)?;
        let query = scrubbed_query(&request.url);
        let headers = keep_request_headers(&request.headers);
        let response_headers = keep_response_header_pairs(response_headers);
        let interaction = Interaction {
            when: WhenSpec {
                method: Some(method_name(request.method).to_string()),
                path: Some(path_of(&request.url).to_string()),
                query_param: (!query.is_empty()).then_some(query),
                header: (!headers.is_empty()).then_some(headers),
                body: request_body,
                body_base64: None,
            },
            then: ThenSpec {
                status: Some(status),
                header: (!response_headers.is_empty()).then_some(response_headers),
                body: response_body,
                body_base64: None,
            },
        };
        recover_guard(self.interactions.lock()).push(interaction);
        Ok(())
    }

    /// The cassette so far, scrubbed: credentials dropped or replaced,
    /// generated ids renamed to placeholders across the whole file, and the
    /// provider's contract headers named for whoever replays it.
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
    ///
    /// # Errors
    ///
    /// [`CassetteError::Secrets`] when the scrubbed text still carries a
    /// secret; [`CassetteError::Parse`] when it does not serialize;
    /// [`CassetteError::Io`] when the directory, the temporary file, or the
    /// rename fails.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), CassetteError> {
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

/// The temporary file [`Recorder::write`] stages a cassette in: a hidden
/// sibling of `path`, so the rename that publishes it stays on one
/// filesystem.
fn temporary_sibling(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map_or_else(Default::default, |name| name.to_string_lossy().into_owned());
    path.with_file_name(format!(".{name}.tmp"))
}
