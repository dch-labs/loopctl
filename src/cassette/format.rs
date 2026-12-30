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
/// The recording format serializes header and query entries as `{name, value}`
/// maps — the shape the first recorder wrote and the committed fixtures keep —
/// so a cassette round-trips through the engine unchanged.
/// A pair is compared on replay exactly as recorded: name and value, no
/// normalisation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pair {
    /// The pair's name, e.g. `content-type` or `key`.
    ///
    /// Serialized as a map key inside the cassette's YAML, matching the
    /// recording format's `{name, value}` shape.
    /// A header name is looked up without regard to case; the value beside it
    /// is compared exactly, so the name is the loose half of a pair.
    pub name: String,

    /// The pair's value exactly as recorded (post-scrub).
    ///
    /// Replay matches this verbatim, so any rewrite (the sensitive query scrub,
    /// an id rename) must be mirrored by the replay-side client configuration.
    /// That is why replay clients are configured with
    /// [`CASSETTE_KEY`](crate::cassette::CASSETTE_KEY): the scrubber writes
    /// that value where a credential stood.
    pub value: String,
}

/// The recorded request side of one interaction.
///
/// Only the fields the engine records and matches; unknown fields in a file are
/// ignored on load and dropped on rewrite.
/// A field the recording left open constrains nothing on replay, and
/// `body_base64` is kept for the round-trip but refused at replay, since a
/// binary body has no matcher here.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WhenSpec {
    /// The HTTP method, e.g. `POST`.
    ///
    /// Recorded verbatim from the accepted request and matched exactly on
    /// replay.
    /// Spellings are compared after upper-casing both sides, so a recording of
    /// `post` and a request of `POST` route together; an absent method routes
    /// on anything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,

    /// The request path, e.g. `/v1/chat/completions`.
    ///
    /// Includes the provider's full path prefix — the forwarding proxy
    /// preserves it, so the cassette and the replay request agree.
    /// The host is never part of it: the same cassette replays against whatever
    /// base URL a client is configured with, as long as the path matches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,

    /// The scheme and host the request went to, when the recording kept it.
    ///
    /// Recorded beside the path by a recording transport and by
    /// [`Recorder::record`](crate::cassette::Recorder::record), with any
    /// userinfo left out. Replay requires it only where a route holds
    /// recordings of more than one origin — a capture that spoke to two hosts
    /// on one path — so that each host is served its own response; a route
    /// with one origin, or none, still replays wherever the cassette is
    /// replayed. A cassette written before the field existed reads it as
    /// absent, and a hand-written fixture may leave it out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,

    /// Recorded query parameters, matched exactly.
    ///
    /// Sensitive names keep their slot with the scrubbed dummy value, because
    /// replay clients send that same dummy.
    /// Every recorded pair must be present in the request with its recorded
    /// value; pairs the request sends beyond the recording are ignored, and
    /// their order is never compared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_param: Option<Vec<Pair>>,

    /// Recorded request headers — the match allowlist only.
    ///
    /// `content-type` and `accept` as captured by the recording rule;
    /// credential-bearing headers never enter this list.
    /// Every recorded pair must match the request by value, with one looseness
    /// the wire asks for: a recorded `accept` of `*/*` is satisfied by a
    /// request that sends no `accept` at all, since that is what the wildcard
    /// means.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<Vec<Pair>>,

    /// The exact request body bytes, matched verbatim.
    ///
    /// This field is the outbound-drift guard: a client that builds one byte
    /// differently than the recorded request misses the replay.
    /// A miss is a [`Miss::BodyMismatch`](crate::cassette::Miss::BodyMismatch)
    /// naming how many recorded interactions shared the request's route.
    /// A field left out matches any request body — the looseness a
    /// hand-written fixture may want — which is why a recording never leaves
    /// it out: a request with no bytes is recorded as the empty string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,

    /// Binary request bodies.
    ///
    /// Kept on round-trip but refused at replay: none of the supported
    /// providers send binary requests, and a binary matcher cannot be silently
    /// skipped without losing the drift guard.
    /// Replay refuses such an interaction with
    /// [`Miss::BinaryBody`](crate::cassette::Miss::BinaryBody), and the
    /// recorder refuses a binary body by name, so a cassette never gains one
    /// through this engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_base64: Option<String>,
}

/// The recorded response side of one interaction.
///
/// Everything here is served verbatim on replay after the scrub pass; nothing
/// in it participates in request matching.
/// Only the allowlisted headers remain after that pass, so nothing
/// provider-specific leaks into a committed file, and the status is served as
/// recorded — a 429 included.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ThenSpec {
    /// The response status code.
    ///
    /// Served as-is on replay — including error statuses a scenario
    /// deliberately recorded (a 429 cassette must fail the request).
    /// Replay never reclassifies it: the caller reads the status exactly as the
    /// provider answered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,

    /// The response headers after the allowlist pass.
    ///
    /// Only the response allowlist survives the scrub, so nothing
    /// provider-specific leaks into the committed file.
    /// `content-type` and `retry-after` alone remain, because the SSE parser
    /// keys off the first and the retry machinery parses the second; everything
    /// else is dropped before the file is written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<Vec<Pair>>,

    /// The response body verbatim (ids already placeholdered).
    ///
    /// Not matched on replay — responses are served, requests are matched — so
    /// nondeterministic model text between recordings is fine; only the ids are
    /// renamed, for stable diffs.
    /// A generated id under a known prefix becomes a placeholder file-wide, so
    /// a re-recorded cassette differs only in the model's wording.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,

    /// Binary response bodies.
    ///
    /// Same refusal as [`WhenSpec::body_base64`]: every body these providers
    /// stream is UTF-8 JSON or SSE, and replay refuses rather than serving
    /// nothing for a binary payload.
    /// The refusal is by name, through
    /// [`Miss::BinaryBody`](crate::cassette::Miss::BinaryBody), so a binary
    /// cassette is never mistaken for an empty one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_base64: Option<String>,

    /// Whether the response body was read to its end.
    ///
    /// `None` — the default, and every file written before this field
    /// existed — means it was: the body is the provider's whole answer.
    /// `Some(false)` means the caller stopped reading before the end, so
    /// the body is a prefix — how most streamed responses are recorded, a
    /// client dropping the stream once the provider's terminal event has
    /// arrived. Replay serves such a recording as it is; the marker is for
    /// whoever reads the cassette. `Some(true)` means what `None` means;
    /// the recorder never writes it, though a file that carries it keeps
    /// it through parsing and serialization unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_complete: Option<bool>,
}

/// One recorded request/response exchange.
///
/// A cassette file holds a sequence of these, one per HTTP interaction, in the
/// order the scenario drove them.
/// The file's framing — a bare sequence or the versioned mapping — wraps them;
/// the interaction itself is the same in both.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Interaction {
    /// The request the provider accepted.
    ///
    /// Everything replay matches on lives here.
    /// The response beside it is never consulted for a match.
    pub when: WhenSpec,

    /// The response the provider returned.
    ///
    /// Everything replay serves lives here.
    /// Nothing in it participates in request matching, so a re-recorded answer
    /// that differs in wording still replays against the same request.
    pub then: ThenSpec,
}

/// A cassette as the engine reads and writes it: the interactions plus the
/// framing a written file names.
///
/// Serialized as a mapping of `version`, `provider`, and `interactions` —
/// and `refusals` on the account of a refused session, and nothing else: a
/// field outside those fails to parse, since the format knows no other. A
/// bare sequence — the committed fixtures' framing — parses too, with
/// [`FORMAT_VERSION`] implied and the provider taken from the directory the
/// file sits in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CassetteFile {
    /// The format version the file was written under.
    ///
    /// [`FORMAT_VERSION`] for everything this engine reads; a file naming
    /// another version is refused by [`read`](Self::read).
    /// It is refused whole rather than read field by field, since a shape this
    /// engine does not know cannot be guessed at.
    pub version: u32,

    /// The provider the interactions were recorded against.
    ///
    /// Names the cassette's wire dialect — the directory a fixture sits in, or
    /// the value a written file carries — and selects the contract headers
    /// replay asserts are present.
    /// The selection is
    /// [`contract_headers`](crate::cassette::replay::contract_headers); an
    /// unknown provider asserts nothing beyond the recorded bytes.
    pub provider: String,

    /// The recorded exchanges, in the order the scenario drove them.
    ///
    /// Replay serves them in this order, and the scrubber renames ids across
    /// the whole sequence, so an id one response mints still matches the
    /// request that echoes it later.
    /// The first matching interaction wins a replay, as the harness's first
    /// registered mock does.
    pub interactions: Vec<Interaction>,

    /// How many exchanges the session that wrote this file refused or lost,
    /// when the file is the account of a refused publication.
    ///
    /// The recorder writes the account of a session whose publication it
    /// refused beside the destination — the scrubbed, scanned exchanges the
    /// session held — as `<stem>.refused.<attempt>.yaml`, and that file is a
    /// record of what the session saw, not a cassette: it lacks every
    /// exchange the session refused or lost, and a replay built from it
    /// would miss one only when a request went looking for it. This field is
    /// the marker that says so in the file itself, and [`parse`](Self::parse)
    /// refuses a file that carries it with
    /// [`CassetteError::IncompleteCapture`] — the refusal a checked handoff
    /// gives a capture with an exchange missing — so an account cannot be
    /// loaded as a fixture by naming it.
    ///
    /// `None` in every cassette this engine writes and in every fixture,
    /// those written before the field existed included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusals: Option<usize>,
}

/// Why a cassette could not be read, written, or replayed.
///
/// Every way the engine refuses a file or an exchange, named so a caller can
/// tell a bad recording from a bad request.
/// The set is `#[non_exhaustive]`: a newer engine may refuse for a reason this
/// one does not know.
#[derive(Debug)]
#[non_exhaustive]
pub enum CassetteError {
    /// The file could not be read or written.
    ///
    /// The operating system's own error, for a missing file, an unreadable
    /// directory, or a failed rename.
    /// The [`source`](std::error::Error::source) is the `io::Error` itself.
    Io(std::io::Error),
    /// The text is not a cassette this format knows.
    ///
    /// Either the shape is neither framing, or a mapping names a field the
    /// format does not define.
    /// The latter is refused by name, since a field from a newer engine cannot
    /// be guessed at; the YAML error says which.
    Parse(serde_yaml_ng::Error),
    /// The cassette text carries what must never be committed.
    ///
    /// One message per finding, as
    /// [`scan_for_secrets`](crate::cassette::scan_for_secrets) reports them.
    /// Nothing was written: a caller shows the findings to the human who
    /// recorded the session.
    Secrets(Vec<String>),
    /// The file names a format version this engine does not read.
    ///
    /// A recording from a newer engine: refused whole rather than read field by
    /// field, since a shape this engine does not know cannot be guessed at.
    /// The two figures ride along so the caller can say how far ahead the file
    /// is.
    Version {
        /// The version the file names.
        ///
        /// Reported as written, so the reader can tell how far ahead the file
        /// is.
        /// It is checked against `supported` after the shape parses, so a bad
        /// version is reported as itself and not as a malformed field.
        found: u32,
        /// The version this engine reads.
        ///
        /// [`FORMAT_VERSION`], for the reader to compare against `found`.
        /// A file at any other version is refused whole.
        supported: u32,
    },
    /// A binary body was handed to the recorder, which writes text bodies only.
    ///
    /// The recording is refused rather than dropped: an exchange recorded
    /// without its body would replay as a lie.
    /// Replay refuses a cassette that carries one the same way, through
    /// [`Miss::BinaryBody`](crate::cassette::Miss::BinaryBody).
    BinaryBody,
    /// Exchanges were refused or lost during the capture, so a cassette of
    /// the rest would be missing them — or the file is the account of a
    /// refused publication, which is no cassette at all.
    ///
    /// A recording transport refuses a binary body by name and lets the live
    /// exchange go on, so the session succeeds while the capture grows a
    /// hole; a carrier that fails mid-body loses its exchange the same way,
    /// the live reader getting the error. The recorder counts both, and a
    /// write refuses to publish what is left as though it were the whole
    /// session. The account a refused publication is recorded in carries the
    /// count in its `refusals` field, and this reader refuses a file that
    /// carries the field with this variant — the count it holds, zero
    /// included — so a host pointing replay at an account is told what the
    /// file is rather than missing an exchange only when a request goes
    /// looking for it. A reader that predates the field refuses the file too,
    /// as one naming a field the format does not define, and its error does
    /// not say that the file is the account of a refused publication.
    IncompleteCapture {
        /// The exchanges the recorder refused or lost during this capture.
        ///
        /// Counted as they were refused, before any scrub. A host comparing
        /// it with its own exchange count knows exactly how short the cassette
        /// would be.
        refused: usize,
    },
    /// The file at the path is larger than a cassette is read for.
    ///
    /// Both readers of a destination — this constructor, and a `to_file`
    /// recording's retirement of what sits at its path — read at most
    /// [`CassetteFile::READ_LIMIT`] bytes, so a host-sized file is never
    /// pulled into memory whole and parsed before it fails. A cassette past
    /// the bound exists only for a recording few hosts make; one that
    /// large is left where it is, and the operator decides.
    TooLarge {
        /// The file's size in bytes, as the filesystem reported it.
        ///
        /// Measured by `metadata` before any byte was read, so an operator
        /// comparing it with `limit` knows how far past the bound the file
        /// is without opening it.
        size: u64,
        /// The most a reader reads, in bytes.
        ///
        /// The bound the reader was given —
        /// [`CassetteFile::READ_LIMIT`](CassetteFile::READ_LIMIT) for both
        /// shipped readers — so the message names the rule it enforced.
        limit: u64,
    },
    /// Record mode was asked for with no transport to forward through.
    ///
    /// A recording needs a carrier to the real provider, and running the
    /// session against nothing would record an exchange that never happened.
    /// The switch refuses instead of silently recording nothing.
    RecordingWithoutTransport,
}

/// The provider a cassette at `path` is recorded against, read from the
/// directory it sits in (`tests/cassettes/<provider>/<scenario>.yaml`).
///
/// The spelling both framings agree on: a bare sequence takes its provider
/// from here, a written file is put here so its replay reads the same wire's
/// contract headers. A file with no directory names no provider.
pub(crate) fn directory_provider(path: &Path) -> String {
    path.parent()
        .and_then(Path::file_name)
        .map_or_else(Default::default, |name| name.to_string_lossy().into_owned())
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

/// Read at most `limit` bytes of the file at `path` as text, refusing a
/// larger file by name before any of it is read.
///
/// The one reader both destinations share: `CassetteFile::read` for a host
/// opening a cassette, and a recording's retirement of what sits at its
/// path. The size is taken from the file's metadata, so an oversized file
/// costs a stat and nothing else, and the read itself is capped at `limit`
/// as well, so a file that grew between the two checks is cut off rather
/// than read whole.
///
/// # Errors
///
/// [`CassetteError::Io`] when the file cannot be opened, measured, or read;
/// [`CassetteError::TooLarge`] when its size exceeds `limit`.
pub(crate) fn read_within(path: &Path, limit: u64) -> Result<String, CassetteError> {
    use std::io::Read as _;
    let file = std::fs::File::open(path)?;
    let size = file.metadata()?.len();
    if size > limit {
        return Err(CassetteError::TooLarge { size, limit });
    }
    let mut text = String::new();
    file.take(limit).read_to_string(&mut text)?;
    Ok(text)
}

impl CassetteFile {
    /// Read the cassette at `path`.
    ///
    /// The most bytes of a file either reader reads as a cassette.
    ///
    /// Generous beside any cassette a session writes, so the bound is met
    /// only by a file that is not one or a recording few hosts make. A
    /// reader that finds a larger file refuses it as
    /// [`TooLarge`](CassetteError::TooLarge) rather than reading it into
    /// memory whole, and reads a file at or under it whole and parses it.
    pub const READ_LIMIT: u64 = 64 * 1024 * 1024;

    /// A bare sequence takes its provider from the file's directory; a
    /// mapping names its own. The version is checked after the shape.
    /// The file is read only up to [`READ_LIMIT`](Self::READ_LIMIT) bytes:
    /// a larger one is refused by name, never pulled into memory whole.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Io`] when the file cannot be read;
    /// [`CassetteError::TooLarge`] when it exceeds
    /// [`READ_LIMIT`](Self::READ_LIMIT); [`CassetteError::Parse`] when the
    /// text is neither framing or names a field the format does not define;
    /// [`CassetteError::Version`] when the file names a version other than
    /// [`FORMAT_VERSION`]; [`CassetteError::IncompleteCapture`] when the
    /// file is the account of a refused session — its `refusals` marker —
    /// which is a record of what a session saw and not a cassette.
    pub fn read(path: impl AsRef<Path>) -> Result<Self, CassetteError> {
        let path = path.as_ref();
        let text = read_within(path, Self::READ_LIMIT)?;
        Self::parse(&text, &directory_provider(path))
    }

    /// Parse cassette text, with `directory_provider` standing in for the
    /// provider when the text is a bare sequence.
    ///
    /// The two framings share the interaction model, so this is the one reader
    /// for both: a sequence is the committed fixtures' shape, a mapping is what
    /// [`to_yaml`](Self::to_yaml) writes.
    /// The version is checked after the shape parses, so a bad version is
    /// reported as itself and not as a malformed field.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Parse`] for any shape or field outside the format;
    /// [`CassetteError::Version`] for a version other than
    /// [`FORMAT_VERSION`]; [`CassetteError::IncompleteCapture`] for the
    /// account of a refused session, which is no cassette to replay.
    pub fn parse(text: &str, directory_provider: &str) -> Result<Self, CassetteError> {
        let document: serde_yaml_ng::Value = serde_yaml_ng::from_str(text)?;
        let file = if document.is_sequence() {
            Self {
                version: FORMAT_VERSION,
                provider: directory_provider.to_string(),
                interactions: serde_yaml_ng::from_value(document)?,
                refusals: None,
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
        if let Some(refused) = file.refusals {
            return Err(CassetteError::IncompleteCapture { refused });
        }
        Ok(file)
    }

    /// The cassette as the framed YAML [`parse`](Self::parse) reads back.
    ///
    /// The mapping names the format version and the provider ahead of the
    /// interactions, so a written file is self-describing where a fixture
    /// relies on its directory.
    /// [`parse`](Self::parse) reads it back equal.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Parse`] when the interactions do not serialize.
    pub fn to_yaml(&self) -> Result<String, CassetteError> {
        Ok(serde_yaml_ng::to_string(self)?)
    }
}
