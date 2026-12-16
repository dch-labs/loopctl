//! The cassette format: what a cassette file holds and how it is read.
//!
//! Two framings share one interaction model. The committed fixtures under
//! `tests/cassettes/<provider>/` are a bare YAML sequence of interactions —
//! the shape the first recorder wrote — and stay exactly that; a file
//! [`CassetteFile::to_yaml`] writes is a mapping naming its format version
//! and provider ahead of the same sequence. [`CassetteFile::read`] accepts
//! both, deriving the provider of a bare sequence from its directory, and
//! refuses any other shape by name: a field the format does not know is a
//! recording from a newer engine, not something to guess at.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// The cassette format this engine reads and writes.
///
/// Version 1 is the interaction model below — method, path, query and
/// header pairs, text or base64 bodies — in either framing. A file naming
/// another version is refused by [`CassetteFile::read`] rather than read
/// field by field.
pub const FORMAT_VERSION: u32 = 1;

/// One name/value pair as it appears in a cassette (headers, query).
///
/// The recording format serializes header and query entries as
/// `{name, value}` maps; this mirrors that shape so a cassette round-trips
/// through the engine unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pair {
    /// The pair's name, e.g. `content-type` or `key`.
    ///
    /// Serialized as a map key inside the cassette's YAML, matching the
    /// recording format's `{name, value}` shape.
    pub name: String,

    /// The pair's value exactly as recorded (post-scrub).
    ///
    /// Replay matches this verbatim, so any rewrite (the sensitive query
    /// scrub, an id rename) must be mirrored by the replay-side client
    /// configuration.
    pub value: String,
}

/// The recorded request side of one interaction.
///
/// Only the fields the engine records and matches; unknown fields in a
/// file are ignored on load and dropped on rewrite.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WhenSpec {
    /// The HTTP method, e.g. `POST`.
    ///
    /// Recorded verbatim from the accepted request and matched exactly on
    /// replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,

    /// The request path, e.g. `/v1/chat/completions`.
    ///
    /// Includes the provider's full path prefix — the forwarding proxy
    /// preserves it, so the cassette and the replay request agree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,

    /// Recorded query parameters, matched exactly.
    ///
    /// Sensitive names keep their slot with the scrubbed dummy value,
    /// because replay clients send that same dummy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_param: Option<Vec<Pair>>,

    /// Recorded request headers — the match allowlist only.
    ///
    /// `content-type` and `accept` as captured by the recording rule;
    /// credential-bearing headers never enter this list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<Vec<Pair>>,

    /// The exact request body bytes, matched verbatim.
    ///
    /// This field is the outbound-drift guard: a client that builds one
    /// byte differently than the recorded request misses the replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,

    /// Binary request bodies.
    ///
    /// Kept on round-trip but refused at replay: none of the supported
    /// providers send binary requests, and a binary matcher cannot be
    /// silently skipped without losing the drift guard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_base64: Option<String>,
}

/// The recorded response side of one interaction.
///
/// Everything here is served verbatim on replay after the scrub pass;
/// nothing in it participates in request matching.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ThenSpec {
    /// The response status code.
    ///
    /// Served as-is on replay — including error statuses a scenario
    /// deliberately recorded (a 429 cassette must fail the request).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,

    /// The response headers after the allowlist pass.
    ///
    /// Only the response allowlist survives the scrub, so nothing
    /// provider-specific leaks into the committed file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<Vec<Pair>>,

    /// The response body verbatim (ids already placeholdered).
    ///
    /// Not matched on replay — responses are served, requests are matched
    /// — so nondeterministic model text between recordings is fine; only
    /// the ids are renamed, for stable diffs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,

    /// Binary response bodies.
    ///
    /// Same refusal as [`WhenSpec::body_base64`]: every body these
    /// providers stream is UTF-8 JSON or SSE, and replay refuses rather
    /// than serving nothing for a binary payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_base64: Option<String>,
}

/// One recorded request/response exchange.
///
/// A cassette file holds a sequence of these, one per HTTP interaction, in
/// the order the scenario drove them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Interaction {
    /// The request the provider accepted.
    ///
    /// Everything replay matches on lives here.
    pub when: WhenSpec,

    /// The response the provider returned.
    ///
    /// Everything replay serves lives here.
    pub then: ThenSpec,
}

/// A cassette as the engine reads and writes it: the interactions plus the
/// framing a written file names.
///
/// Serialized as a mapping of `version`, `provider`, and `interactions`;
/// a field outside those three fails to parse, since the format knows no
/// other. A bare sequence — the committed fixtures' framing — parses too,
/// with [`FORMAT_VERSION`] implied and the provider taken from the
/// directory the file sits in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CassetteFile {
    /// The format version the file was written under.
    ///
    /// [`FORMAT_VERSION`] for everything this engine reads; a file naming
    /// another version is refused by [`read`](Self::read).
    pub version: u32,

    /// The provider the interactions were recorded against.
    ///
    /// Names the cassette's wire dialect — the directory a fixture sits in,
    /// or the value a written file carries — and selects the contract
    /// headers replay asserts are present.
    pub provider: String,

    /// The recorded exchanges, in the order the scenario drove them.
    ///
    /// Replay serves them in this order, and the scrubber renames ids across the
    /// whole sequence, so an id one response mints still matches the request that
    /// echoes it later.
    pub interactions: Vec<Interaction>,
}

/// Why a cassette could not be read, written, or replayed.
///
/// Every way the engine refuses a file or an exchange, named so a caller can
/// tell a bad recording from a bad request.
#[derive(Debug)]
#[non_exhaustive]
pub enum CassetteError {
    /// The file could not be read or written.
    ///
    /// The operating system's own error, for a missing file, an unreadable
    /// directory, or a failed rename.
    Io(std::io::Error),
    /// The text is not a cassette this format knows — a bad shape, or a
    /// field the format does not define.
    Parse(serde_yaml_ng::Error),
    /// The cassette text carries what must never be committed — one
    /// message per finding, as [`scan_for_secrets`](crate::cassette::scan_for_secrets)
    /// reports them; nothing was written.
    Secrets(Vec<String>),
    /// The file names a format version this engine does not read.
    ///
    /// A recording from a newer engine: refused whole rather than read field by
    /// field, since a shape this engine does not know cannot be guessed at.
    Version {
        /// The version the file names.
        ///
        /// Reported as written, so the reader can tell how far ahead the file is.
        found: u32,
        /// The version this engine reads.
        ///
        /// [`FORMAT_VERSION`], for the reader to compare against `found`.
        supported: u32,
    },
    /// A binary body was handed to the recorder, which writes text bodies
    /// only; the recording is refused rather than dropped.
    BinaryBody,
}

impl From<std::io::Error> for CassetteError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<serde_yaml_ng::Error> for CassetteError {
    fn from(error: serde_yaml_ng::Error) -> Self {
        Self::Parse(error)
    }
}

impl CassetteFile {
    /// Read the cassette at `path`.
    ///
    /// A bare sequence takes its provider from the file's directory; a
    /// mapping names its own. The version is checked after the shape.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Io`] when the file cannot be read;
    /// [`CassetteError::Parse`] when the text is neither framing or names a
    /// field the format does not define; [`CassetteError::Version`] when the
    /// file names a version other than [`FORMAT_VERSION`].
    pub fn read(path: impl AsRef<Path>) -> Result<Self, CassetteError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)?;
        let provider = path
            .parent()
            .and_then(Path::file_name)
            .map_or_else(Default::default, |name| name.to_string_lossy().into_owned());
        Self::parse(&text, &provider)
    }

    /// Parse cassette text, with `directory_provider` standing in for the
    /// provider when the text is a bare sequence.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Parse`] for any shape or field outside the format;
    /// [`CassetteError::Version`] for a version other than
    /// [`FORMAT_VERSION`].
    pub fn parse(text: &str, directory_provider: &str) -> Result<Self, CassetteError> {
        let document: serde_yaml_ng::Value = serde_yaml_ng::from_str(text)?;
        let file = if document.is_sequence() {
            Self {
                version: FORMAT_VERSION,
                provider: directory_provider.to_string(),
                interactions: serde_yaml_ng::from_value(document)?,
            }
        } else {
            serde_yaml_ng::from_value(document)?
        };
        if file.version != FORMAT_VERSION {
            return Err(CassetteError::Version {
                found: file.version,
                supported: FORMAT_VERSION,
            });
        }
        Ok(file)
    }

    /// The cassette as the framed YAML [`parse`](Self::parse) reads back.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Parse`] when the interactions do not serialize.
    pub fn to_yaml(&self) -> Result<String, CassetteError> {
        Ok(serde_yaml_ng::to_string(self)?)
    }
}
