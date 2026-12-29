//! The provider record/replay engine: cassette format, scrubber, replay
//! index, recorder, and the transports that compose record or replay onto a
//! client.
//!
//! A cassette is a YAML file of recorded HTTP exchanges — the exact
//! request bytes a provider accepted and the exact response it returned —
//! scrubbed of credentials before anything is written. Replay matches
//! method, path, query, the recorded header allowlist, and **body bytes**,
//! so a request built differently from the recording misses: that miss is
//! the outbound-drift guard. Every committed fixture under
//! `tests/cassettes/` parses with [`CassetteFile::read`], and this module is
//! the crate's one scrubber and scanner: nothing else carries a copy.
//!
//! - [`self::format`] is the on-disk shape: [`CassetteFile`],
//!   [`Interaction`](format::Interaction), [`CassetteError`], and
//!   [`FORMAT_VERSION`].
//! - [`self::scrub`] is the scrub policy: credentials never enter a file,
//!   provider-generated ids become deterministic placeholders, and
//!   [`scan_for_secrets`] reads a finished file for anything that must
//!   never be committed.
//! - [`self::replay`] is [`ReplayIndex`], which finds the interaction a
//!   [`TransportRequest`](crate::transport::TransportRequest) replays
//!   against, by bytes, and serves it.
//! - [`self::record`] is [`Recorder`], which collects exchanges into a cassette
//!   and writes it atomically, refusing a file that carries a secret.
//! - [`self::transport`] is the two transports a host composes onto any
//!   provider client through `with_transport` — [`ReplayTransport`], which
//!   answers from a cassette and fails an unrecorded request by name, and
//!   [`RecordingTransport`], which wraps the client's own carrier — and
//!   [`Cassette::from_env`](transport::Cassette::from_env), the switch that
//!   picks one from the environment.
//!
//! Recording is a deliberate human act, decided by
//! [`CassetteMode::from_env`]: nothing here reads credentials, and nothing
//! is written unless a caller hands the recorder real exchanges.
//!
//! # Example
//!
//! ```
//! use loopctl::cassette::{CassetteFile, FORMAT_VERSION};
//!
//! let file = CassetteFile {
//!     version: FORMAT_VERSION,
//!     provider: "openai".to_string(),
//!     interactions: Vec::new(),
//!     refusals: None,
//! };
//! let yaml = file.to_yaml().expect("a cassette serializes");
//! assert_eq!(
//!     CassetteFile::parse(&yaml, "ignored").expect("it parses back"),
//!     file,
//!     "a framed cassette round-trips; the provider named inside wins over the
//! directory"
//! );
//! ```

#[cfg(feature = "cassette")]
pub mod format;
#[cfg(feature = "cassette")]
pub mod record;
#[cfg(feature = "cassette")]
pub mod replay;
#[cfg(feature = "cassette")]
pub mod scrub;
#[cfg(feature = "cassette")]
pub mod transport;

#[cfg(feature = "cassette")]
pub use format::{CassetteError, CassetteFile, FORMAT_VERSION};
#[cfg(feature = "cassette")]
pub use record::Recorder;
#[cfg(feature = "cassette")]
pub use replay::{Miss, ReplayIndex, ReplayPolicy};
#[cfg(feature = "cassette")]
pub use scrub::{CASSETTE_KEY, scan_for_secrets};
#[cfg(feature = "cassette")]
pub use transport::{Cassette, CassetteOptions, RecordingTransport, ReplayTransport};

use std::fmt;

/// The environment variable that selects record or replay.
///
/// `record` records, anything else replays ([`CassetteMode::from_env`]); for a
/// host composing a transport, unset means no cassette at all
/// ([`Cassette::from_env`](transport::Cassette::from_env)).
/// The two readers differ on unset on purpose: a replay suite always has a
/// cassette to serve from, while a host that never heard of one must run
/// unchanged.
pub const MODE_ENV: &str = "LOOPCTL_CASSETTE";

/// Whether a session records or replays.
///
/// Selected by `LOOPCTL_CASSETTE` through [`from_env`](Self::from_env):
/// `record` to record, anything else — including unset — replays. Replay is
/// the default because it is the hermetic, credential-free mode CI runs;
/// recording cannot happen by accident.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CassetteMode {
    /// Serve recorded interactions; miss on any byte drift.
    ///
    /// The hermetic mode CI runs: no network, dummy credentials, and every
    /// recorded interaction found exactly as it was recorded.
    /// A miss fails the exchange by name — as a [`Miss`] from the index and
    /// as a configuration error through [`ReplayTransport`] — so a drifted
    /// request is never served the wrong response.
    Replay,
    /// Forward to the real provider and capture the exchange.
    ///
    /// Entered only through the deliberate-act environment; the captured
    /// exchanges are scrubbed before anything is written.
    /// The recorder keeps what the scrub policy allows and nothing else, and a
    /// cassette is written only when a host asks for one.
    Record,
}

impl CassetteMode {
    /// The mode the environment asks for.
    ///
    /// `LOOPCTL_CASSETTE=record` selects [`Record`](Self::Record); unset or any
    /// other value selects [`Replay`](Self::Replay).
    /// Unset and unknown values both read as replay, so a typo cannot start a
    /// recording; the host-facing
    /// [`Cassette::from_env`](transport::Cassette::from_env) reads unset as no
    /// cassette instead.
    #[must_use]
    pub fn from_env() -> Self {
        match std::env::var(MODE_ENV).as_deref() {
            Ok("record") => Self::Record,
            _ => Self::Replay,
        }
    }
}

impl fmt::Display for CassetteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "cassette i/o: {error}"),
            Self::Parse(error) => write!(f, "cassette does not parse: {error}"),
            Self::Secrets(violations) => write!(
                f,
                "cassette carries what must never be committed: {}",
                violations.join("; ")
            ),
            Self::Version { found, supported } => write!(
                f,
                "cassette format version {found} is not supported (this engine reads {supported})"
            ),
            Self::BinaryBody => write!(
                f,
                "a binary body has no text form in this format version; the recording is refused rather than dropped"
            ),
            Self::IncompleteCapture { refused: 0 } => write!(
                f,
                "the file is the account of a refused publication, not a cassette: its session's capture was never published"
            ),
            Self::IncompleteCapture { refused } => write!(
                f,
                "cassette capture is incomplete: {refused} exchange(s) were refused by the recorder, so the rest is not the session"
            ),
            Self::RecordingWithoutTransport => write!(
                f,
                "cassette record mode needs an inner transport to forward through; nothing was recorded"
            ),
            Self::TooLarge { size, limit } => write!(
                f,
                "cassette is {size} bytes, more than the {limit} a reader reads; it was not opened"
            ),
        }
    }
}

impl std::error::Error for CassetteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Parse(error) => Some(error),
            Self::Secrets(_)
            | Self::Version { .. }
            | Self::BinaryBody
            | Self::IncompleteCapture { .. }
            | Self::RecordingWithoutTransport
            | Self::TooLarge { .. } => None,
        }
    }
}
