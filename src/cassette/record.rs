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

use std::fs::OpenOptions;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::recover_guard;
use crate::transport::{Header, TransportRequest};

use super::format::{
    CassetteError, CassetteFile, FORMAT_VERSION, Interaction, Pair, ThenSpec, WhenSpec,
};
use super::replay::method_name;
use super::scrub::{
    keep_request_headers, keep_response_header_pairs, origin_of, path_of, scan_for_secrets, scrub,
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
    /// What the capture holds so far, under one lock.
    ///
    /// Shared so a transport can record from the task that served the
    /// exchange. Held in one structure so that a snapshot of the exchanges
    /// and the refusal count are read together: a write refuses on exactly
    /// the refusals that precede its snapshot, whoever is still recording.
    capture: Mutex<Capture>,

    /// Held by [`write`](Self::write) for its whole duration.
    ///
    /// One recorder can have two writers — a host publishing through the
    /// handle while a `to_file` transport's drop publishes the same path — and
    /// both stage into one sibling file. Under this lock they take turns, so
    /// they never share the staging file and never commit out of order: the
    /// snapshot is taken under the lock too, and the recorder only grows, so
    /// the last writer to take it publishes the fullest cassette.
    publishing: Mutex<()>,

    /// The destinations a write through this recorder has published to, each
    /// as the filesystem spells it.
    ///
    /// Set by the write that succeeded, whichever caller it served — a host
    /// through the handle, or a transport's drop. Read by
    /// [`write_or_retire`](Self::write_or_retire), which retires the cassette
    /// at a path after a failed drop-time write only while that path is not
    /// among them: once the session has published to a destination, what is
    /// there is its own, not a stale one's, while a cassette it published
    /// somewhere else says nothing about this path.
    published: Mutex<Vec<PathBuf>>,
}

/// Which of an attempt's two recovery artifacts a name is for.
///
/// One attempt leaves at most one of each beside the destination: the
/// account of the session whose publication was refused, and the earlier
/// cassette moved aside rather than deleted. Both spell the same attempt
/// stamp and differ only in this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Artifact {
    /// The scrubbed account of the session whose publication was refused.
    ///
    /// Written before the earlier cassette is retired, so the account of
    /// what the session saw survives whatever becomes of the destination.
    Refused,

    /// The earlier cassette, moved aside rather than deleted.
    ///
    /// Kept so a transient error costs neither yesterday's fixture nor the
    /// record of the refusal, and named so replay still misses under the
    /// destination's own name.
    Stale,
}

impl Artifact {
    /// How the artifact is spelled inside its name.
    ///
    /// The word between the stem and the attempt stamp:
    /// `<stem>.<suffix>.<attempt>.yaml`, so an operator reads both the kind
    /// and the attempt off the name alone.
    fn suffix(self) -> &'static str {
        match self {
            Self::Refused => "refused",
            Self::Stale => "stale",
        }
    }
}

/// Where one of an attempt's recovery artifacts goes beside its
/// destination, if the destination names a file.
///
/// `<stem>.<artifact>.<attempt>.yaml` in the destination's own directory:
/// the same directory, so the record of a refusal and the cassette moved
/// aside sit beside the cassette they were meant to be, and an operator
/// looking at one sees the others. The attempt stamp is the destination's
/// own modification time before the refusal touched it — the first stamp
/// nothing has taken, see [`Attempt::unclaimed`] — so a retry against the
/// same destination writes a second account instead of truncating the
/// first, and the two sort by when the fixture they acted on was
/// published. A path with no file name to derive a stem from — the root, a
/// bare `..` — answers `None`, and nothing is written or moved under it.
pub(crate) fn artifact_path(path: &Path, artifact: Artifact, attempt: &Attempt) -> Option<PathBuf> {
    let stem = path.file_stem()?;
    let mut name = stem.to_os_string();
    name.push(".");
    name.push(artifact.suffix());
    name.push(".");
    name.push(attempt.as_str());
    name.push(".yaml");
    Some(path.with_file_name(name))
}

/// What names one attempt to publish to a destination: the destination's
/// modification time as the filesystem reported it before the attempt
/// acted, or `none` when nothing was there — with a serial when an earlier
/// attempt already took that name.
///
/// Both recovery names — the refused account and the stale cassette —
/// carry it, so a second attempt against the same destination never
/// overwrites the first attempt's artifacts: each keeps the stamp of the
/// fixture it acted on, and an operator can tell a retry from the
/// original by the names alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Attempt(String);

impl Attempt {
    /// The stamp for a destination whose earlier cassette had `modified`
    /// as its modification time, `None` when nothing was there.
    ///
    /// Milliseconds since the epoch, as the filesystem's own figure, or
    /// `none` for a destination that held nothing — the stamp a first
    /// attempt against a fresh path carries.
    pub(crate) fn new(modified: Option<std::time::SystemTime>) -> Self {
        Self(
            modified
                .and_then(|modified| modified.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or_else(
                    || "none".to_string(),
                    |since| format!("{}", since.as_millis()),
                ),
        )
    }

    /// The first stamp at `path` that neither of an attempt's artifact
    /// names has taken yet.
    ///
    /// [`new`](Self::new)'s stamp names the fixture the attempt acted on,
    /// which is what an operator reads it for — but a fixture restored
    /// over the destination can carry the very millisecond the copy that
    /// was moved aside carries, and a name derived from the metadata alone
    /// would then be spelling an artifact another attempt wrote: the
    /// refused account truncated, and the move-aside refused because its
    /// target exists, which leaves the destination where it replays. So
    /// the name is allocated rather than derived: the modification time's
    /// own stamp while both artifact names are free, and that stamp with
    /// the first serial that is — `1700000000000-2` — when they are not.
    /// Both artifact names are tested together, so one attempt's account
    /// and its stale copy always carry the same stamp. A name is taken by
    /// anything standing at it, `symlink_metadata` rather than `exists`:
    /// a dangling link is nothing to `exists` and would pass the allocator
    /// only for the write to follow it. An account's staging entry —
    /// `<account>.partial`, which an interrupted write leaves behind —
    /// counts as taken too, so the next attempt moves on to a stamp it can
    /// publish under rather than being refused by the name a write that
    /// never finished had reserved.
    pub(crate) fn unclaimed(path: &Path) -> Self {
        let base = Self::new(
            std::fs::symlink_metadata(path)
                .and_then(|metadata| metadata.modified())
                .ok(),
        );
        let taken = |attempt: &Self| {
            let refused = artifact_path(path, Artifact::Refused, attempt);
            let staged = refused.as_deref().map(staging_name);
            let stale = artifact_path(path, Artifact::Stale, attempt);
            refused
                .iter()
                .chain(staged.iter())
                .chain(stale.iter())
                .any(|named| std::fs::symlink_metadata(named).is_ok())
        };
        let mut attempt = base.clone();
        let mut serial: u32 = 1;
        while taken(&attempt) {
            let Some(next) = serial.checked_add(1) else {
                return base;
            };
            serial = next;
            attempt = Self(format!("{}-{serial}", base.0));
        }
        attempt
    }

    /// The stamp as the recovery names spell it.
    ///
    /// The same figure for the refused account and the stale copy of one
    /// attempt, so the two can be matched by name.
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

/// The name an account is staged under while it is being written.
///
/// Beside the account itself — `<account>.partial` — so the staging entry
/// sits in the destination's own directory and the link that publishes the
/// account stays on one filesystem. Nothing reads it: it is named here once,
/// by the writer that creates it and by the allocator that counts it as a
/// name taken.
fn staging_name(target: &Path) -> PathBuf {
    let mut name = target.as_os_str().to_os_string();
    name.push(".partial");
    PathBuf::from(name)
}

/// Publish the account at `target`, whole or not at all.
///
/// The account is staged under a name of its own beside the destination and
/// linked into place once it is complete, so the name an operator reads
/// never holds half a file: a write that fails, and a run that dies
/// mid-write alike, leaves only the staging entry — `<account>.partial` —
/// and never `target`. The link is what publishes it, and a hard link fails
/// rather than replaces when the name is taken, which is the exclusivity the
/// attempt allocator promised: a session that lost the name to another
/// writes no account at all, and the one already there is untouched. The
/// staging entry is removed once the link is in place, best effort: a
/// filesystem that refuses the removal leaves a complete copy beside the
/// account, which is a name the allocator counts as taken and nothing a
/// reader mistakes for a cassette. A filesystem that cannot hard-link at all
/// fails the link as a taken name does: removal of the staging entry is
/// attempted, best effort, so a filesystem that refuses that removal too
/// leaves the complete `<account>.partial` behind — a name the allocator
/// counts as taken and nothing a reader mistakes for a cassette. No account
/// is published either way, and the refusal stands alone. Answers whether
/// the account is published.
fn publish_account(target: &Path, yaml: &[u8]) -> bool {
    let staging = staging_name(target);
    let Ok(account) = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staging)
    else {
        return false;
    };
    if !finish_account(account, &staging, yaml) {
        return false;
    }
    if std::fs::hard_link(&staging, target).is_err() {
        let _unused = std::fs::remove_file(&staging);
        return false;
    }
    let _unused = std::fs::remove_file(&staging);
    true
}

/// Fill the staged account at `staging` with `yaml`, or leave nothing behind.
///
/// The second half of publishing an account: the staging name is taken first,
/// by an exclusive create, and this is what follows it. A write that fails
/// partway — the disk filling, the file past a limit — removes the staging
/// entry where the filesystem lets it before answering `false`, so a refusal
/// never leaves a half-written account for the notice to disown and the next
/// attempt to count as taken. Answers whether the account is whole.
fn finish_account(mut account: std::fs::File, staging: &Path, yaml: &[u8]) -> bool {
    if account.write_all(yaml).is_ok() {
        return true;
    }
    drop(account);
    let _unused = std::fs::remove_file(staging);
    false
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
            capture: Mutex::new(Capture {
                interactions: Vec::new(),
                refused: 0,
            }),
            publishing: Mutex::new(()),
            published: Mutex::new(Vec::new()),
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
    /// exchange in that case, and nothing is counted: the refusal is the
    /// caller's to act on, so a host that deliberately skips a binary
    /// exchange can still publish the rest through [`write`](Self::write).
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
                origin: origin_of(&request.url),
                query_param: (!query.is_empty()).then_some(query),
                header: (!headers.is_empty()).then_some(headers),
                body: None,
                body_base64: None,
            },
            &request.body,
            status,
            &response_headers,
            body,
            true,
        )
    }

    /// Record one exchange from its already-kept parts: the request's `when`
    /// with its body still to read, and the response as read — `body_complete`
    /// saying whether it was read to its end, which the recording marks when
    /// it was not.
    ///
    /// The transport-facing entry, for a recording transport that scrubbed the
    /// request head when it forwarded and holds the body as it was read back.
    ///
    /// # Errors
    ///
    /// [`CassetteError::BinaryBody`] when either body is not UTF-8 text;
    /// nothing is recorded for the exchange in that case. The refusal is not
    /// counted here: a recording transport counts it on the caller's side,
    /// since nobody is there to decide, while a host through
    /// [`record`](Self::record) decides for itself whether to publish the
    /// rest.
    pub(crate) fn record_exchange(
        &self,
        mut when: WhenSpec,
        request_body: &[u8],
        status: u16,
        response_headers: &[Pair],
        body: &[u8],
        body_complete: bool,
    ) -> Result<(), CassetteError> {
        let (request, response) = match (request_text(request_body), text_or_binary(body)) {
            (Ok(request), Ok(response)) => (request, response),
            (Err(error), _) | (_, Err(error)) => return Err(error),
        };
        when.body = Some(request);
        let interaction = Interaction {
            when,
            then: ThenSpec {
                status: Some(status),
                header: (!response_headers.is_empty()).then_some(response_headers.to_vec()),
                body: response,
                body_base64: None,
                body_complete: (!body_complete).then_some(false),
            },
        };
        recover_guard(self.capture.lock())
            .interactions
            .push(interaction);
        Ok(())
    }

    /// The exchanges the recorder has refused so far.
    ///
    /// Counted by a recording transport alone: a binary body it could not
    /// record, and an exchange the carrier failed to finish, which the live
    /// reader saw as an error. A direct [`record`](Self::record) that returns
    /// its refusal does not count, since the caller was told and decides. A
    /// host that wants to know whether a transport's capture is whole
    /// compares this with zero before trusting the cassette; a nonzero count
    /// makes [`write`](Self::write) refuse.
    #[must_use]
    pub fn refusals(&self) -> usize {
        recover_guard(self.capture.lock()).refused
    }

    /// Count an exchange the capture lost: one the carrier failed to finish.
    ///
    /// Nothing was recorded for it — the live reader got the error. The
    /// count is what tells a publisher, the drop-time write or a host through
    /// [`write`](Self::write), that the capture is incomplete, exactly as a
    /// binary refusal does, so the rest is never published as the whole.
    pub(crate) fn refuse_exchange(&self) {
        recover_guard(self.capture.lock()).refuse();
    }

    /// Whether nothing has been recorded.
    ///
    /// The drop-time writer consults it, so a session that never reached the
    /// provider writes no empty cassette.
    /// It answers before any scrub, so an exchange the recorder will later
    /// refuse still counts as recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        recover_guard(self.capture.lock()).interactions.is_empty()
    }

    /// The cassette so far, scrubbed: credentials dropped or replaced,
    /// generated ids renamed to placeholders across the whole file, and the
    /// provider named for whoever replays it.
    ///
    /// Scrubbing happens here rather than per exchange because the id renames
    /// must be consistent across the whole file; the recorder holds the raw
    /// exchanges until then.
    /// The recorder itself is left as it was, so a host can finish more than
    /// once. The file is returned whatever the refusals: a host that will
    /// inspect it wants it; a host handing a live recording straight to
    /// replay wants [`finish_checked`](Self::finish_checked) instead.
    #[must_use]
    pub fn finish(&self) -> CassetteFile {
        let interactions = recover_guard(self.capture.lock()).interactions.clone();
        self.scrubbed(interactions)
    }

    /// The scrubbed cassette so far, when the capture is whole — the
    /// in-memory handoff to replay.
    ///
    /// One read: the refusal count and the exchanges are taken under the
    /// capture's lock together, and the file is then scanned the way
    /// [`write`](Self::write) scans it — its serialized text for secrets —
    /// so a host cannot obtain an unscanned replay through the checked
    /// path: a response body carrying a key is refused here with the
    /// findings `write` reports. The bound a published file must stay under
    /// is not checked: nothing is read or written, so a capture whose text
    /// weighs more than a cassette file may is still a capture a replay can
    /// be built from, and only [`write`](Self::write) — which would have to
    /// leave that text on a disk — refuses it. The handoff is that scan and
    /// nothing more: it does not wait for a send
    /// still in flight or a body still open, so a host must settle every
    /// send and drop every body first, or the file it hands over lacks that
    /// exchange and a replay built from it misses it.
    /// [`to_file`](crate::cassette::RecordingTransport::to_file) is the
    /// path that does wait. A
    /// [`refusals`](Self::refusals) check followed by [`finish`](Self::finish)
    /// is two reads, and a refusal is free to land between them — so a host
    /// handing a live recording to
    /// [`ReplayTransport`](crate::cassette::ReplayTransport) hands it this.
    ///
    /// # Errors
    ///
    /// [`CassetteError::IncompleteCapture`] with the refusals so far, when
    /// there are any — nothing is cloned or scrubbed then;
    /// [`CassetteError::Parse`] when the scrubbed file does not serialize;
    /// [`CassetteError::Secrets`] when its text still carries a secret, as
    /// [`write`](Self::write) would refuse it.
    pub fn finish_checked(&self) -> Result<CassetteFile, CassetteError> {
        let file = self
            .complete_snapshot()
            .map_err(|refused| CassetteError::IncompleteCapture { refused })?;
        Self::scanned_yaml(&file)?;
        Ok(file)
    }

    /// The exchanges as they stand, provided the capture is complete.
    ///
    /// What [`write`](Self::write) decides on. The refusal count is read
    /// under the capture's lock, and the exchanges are cloned under that
    /// same lock only when the count is zero: a refusal that landed before
    /// the read refuses the write without cloning or scrubbing a cassette
    /// nobody will publish, and one that lands after it cannot have a
    /// later-recorded exchange inside the snapshot. An incomplete capture
    /// stays inspectable through [`finish`](Self::finish).
    ///
    /// # Errors
    ///
    /// The refusals that precede the snapshot, when there are any.
    fn complete_snapshot(&self) -> Result<CassetteFile, usize> {
        let capture = recover_guard(self.capture.lock());
        if capture.refused != 0 {
            return Err(capture.refused);
        }
        let interactions = capture.interactions.clone();
        drop(capture);
        Ok(self.scrubbed(interactions))
    }

    /// The scrubbed cassette for `interactions`, with the provider named.
    ///
    /// The one place a snapshot becomes a file. Every path to one scrubs the
    /// same way, for the writer and for a host inspecting through
    /// [`finish`](Self::finish).
    fn scrubbed(&self, mut interactions: Vec<Interaction>) -> CassetteFile {
        scrub(&mut interactions);
        CassetteFile {
            version: FORMAT_VERSION,
            provider: self.provider.clone(),
            interactions,
            refusals: None,
        }
    }

    /// Write the cassette so far to `path`, atomically.
    ///
    /// The scrubbed text is scanned first: a cassette that carries what must
    /// never be committed is refused with the findings and nothing is
    /// written. Otherwise the text lands in a sibling temporary file that is
    /// renamed over `path`, so a reader never sees a partial cassette and a
    /// failed write leaves the previous file as it was. The staging file is
    /// created exclusively under a name of its own, so a write never touches
    /// a file it did not create.
    /// Writes through one recorder take turns, so a host's own write and a
    /// transport's drop-time write to the same path never share the staging
    /// file nor publish out of order: whichever takes the lock last carries
    /// every exchange recorded before it.
    /// A capture the recorder refused or lost an exchange of is not published
    /// at all: the cassette would be missing it, and a reader could not tell.
    /// The refusal count is read in the same critical section as the
    /// snapshot, so it counts exactly the refusals that precede the snapshot:
    /// one that landed before it refuses the write without cloning or
    /// scrubbing a cassette nobody will publish, and one that lands after it
    /// cannot have a later-recorded exchange inside the snapshot. A published
    /// cassette never carries an exchange recorded after a refusal, whoever
    /// is still recording.
    ///
    /// # Errors
    ///
    /// [`CassetteError::IncompleteCapture`] when the recorder refused or lost
    /// an exchange, whatever else was recorded; [`CassetteError::Secrets`] when
    /// the scrubbed text still carries a secret; [`CassetteError::Parse`]
    /// when it does not serialize; [`CassetteError::Io`] when the directory,
    /// the temporary file, or the rename fails.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), CassetteError> {
        let _turn = recover_guard(self.publishing.lock());
        self.write_under_turn(path.as_ref())
    }

    /// [`write`](Self::write) for the drop-time publisher: the write, and —
    /// when it is refused or fails — the refused capture written beside
    /// the destination and `retire` run under the same turn, and only
    /// while this recorder has published nothing.
    ///
    /// The drop-time writer removes the cassette at the path so a stale one is
    /// not replayed as this run's. Run outside the turn, that removal could
    /// take a cassette a host had just published through the handle in the gap
    /// after the failure; under the turn the two cannot interleave. And a
    /// cassette this recorder published to that same path — the host's own,
    /// before the drop — is not a stale one, so it is never retired: `retire`
    /// is not run once a write through this recorder has succeeded there,
    /// while a write to some other path leaves the retirement in place. What
    /// it returned is handed back for the caller to spell into its notice, and
    /// `None` when it did not run.
    ///
    /// The attempt is allocated here, once, and handed to `retire`: both of
    /// its artifacts — the refused account this writes and the stale copy
    /// the retirement may move the destination to — carry that one stamp,
    /// so an operator matches them by name and neither can land on another
    /// attempt's. Allocating it per artifact instead would let the account
    /// this write takes push the retirement onto a serial of its own.
    pub(crate) fn write_or_retire<R>(
        &self,
        path: &Path,
        retire: impl FnOnce(&CassetteError, Option<PathBuf>, &Attempt) -> R,
    ) -> (Result<(), CassetteError>, Option<R>) {
        let _turn = recover_guard(self.publishing.lock());
        let attempt = Attempt::unclaimed(path);
        let result = self.write_under_turn(path);
        if let Err(error) = &result
            && !self.published_to(path)
        {
            let refused = self.write_refused_capture(path, error, &attempt);
            let outcome = retire(error, refused, &attempt);
            return (result, Some(outcome));
        }
        (result, None)
    }

    /// Write what the recorder holds beside `path`, as the record of a
    /// refused publication, and say where.
    ///
    /// A refusal leaves nothing under `path` — replay must miss — but the
    /// capture it refused is the only account of what the session saw, so
    /// a scrubbed copy of it goes to `<stem>.refused.<attempt>.yaml`
    /// beside the destination — scanned first, the way a publication is,
    /// since the scrub keeps body text and a response may carry a
    /// credential the real write would have refused: a capture whose text
    /// trips the scan writes no account, whatever the refusal was. A
    /// refusal that is itself a secrets finding writes nothing either. The
    /// account's `refusals` count is the capture's own: the count the
    /// incomplete-capture refusal names, or the count held when publication
    /// failed for some other reason — zero included, so a whole capture
    /// whose publication failed that way (the destination a directory, the
    /// disk refusing the rename) is marked with the zero it actually lost,
    /// and no reader takes it for a cassette.
    ///
    /// The account is staged, never opened at its own name: the name
    /// [`Attempt::unclaimed`] chose free for it is taken by a hard link from
    /// a staging entry — see [`publish_account`] — which fails rather than
    /// replaces when something already stands at the name, another session's
    /// account or a link standing where it would be, dangling or not. So the
    /// write neither truncates a record already there nor follows a link to
    /// wherever it points, and a session that loses the race writes nothing
    /// rather than the first session's account going. The account's own name
    /// therefore never holds a half-written file: a failed write leaves only
    /// the staging entry, which the allocator counts as a name taken. The
    /// write is best effort: a destination whose directory will not take
    /// it, or a capture that does not serialize, answers `None` and the
    /// refusal stands alone, exactly as before.
    fn write_refused_capture(
        &self,
        path: &Path,
        error: &CassetteError,
        attempt: &Attempt,
    ) -> Option<PathBuf> {
        if matches!(error, CassetteError::Secrets(_)) {
            return None;
        }
        let target = artifact_path(path, Artifact::Refused, attempt)?;
        let capture = recover_guard(self.capture.lock());
        let mut file = self.scrubbed(capture.interactions.clone());
        let refused = match error {
            CassetteError::IncompleteCapture { refused } => *refused,
            _ => capture.refused,
        };
        file.refusals = Some(refused);
        let yaml = Self::published_yaml(&file).ok()?;
        publish_account(&target, yaml.as_bytes()).then_some(target)
    }

    /// Whether a write through this recorder has published to `path`.
    ///
    /// Compared as the filesystem spells the two, so a relative and an
    /// absolute spelling of one file are the same destination. A cassette
    /// the session published to some other path is not at this one.
    fn published_to(&self, path: &Path) -> bool {
        let spelled = resolved(path);
        recover_guard(self.published.lock()).contains(&spelled)
    }

    /// The write itself, under a turn of the publishing lock the caller holds.
    ///
    /// The destination is recorded as published only once the rename has
    /// landed, so a failed write leaves it a candidate for retirement.
    ///
    /// # Errors
    ///
    /// As [`write`](Self::write): the capture incomplete, a secret in the
    /// scrubbed text, a serialization failure, or an I/O failure.
    fn write_under_turn(&self, path: &Path) -> Result<(), CassetteError> {
        let file = self
            .complete_snapshot()
            .map_err(|refused| CassetteError::IncompleteCapture { refused })?;
        let yaml = Self::published_yaml(&file)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        StagingFile::create(path)?.persist(path, yaml.as_bytes())?;
        recover_guard(self.published.lock()).push(resolved(path));
        Ok(())
    }

    /// The scrubbed file as text, serialized and scanned for secrets.
    ///
    /// What the checked handoff asks: a secret can sit anywhere in the
    /// text — inside a response body, which the scrub policy keeps — so the
    /// scan reads it. What it does not ask is how much text there is: the
    /// bound belongs to the paths that write a file (see
    /// [`published_yaml`](Self::published_yaml)), and a capture handed over
    /// in memory is no file.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Parse`] when the file does not serialize;
    /// [`CassetteError::Secrets`] when the text still carries a secret.
    fn scanned_yaml(file: &CassetteFile) -> Result<String, CassetteError> {
        Self::scanned_text(file.to_yaml()?)
    }

    /// `yaml` once the secret scan has read it, or the findings it made.
    ///
    /// The scan every publication and the checked handoff share: the text as
    /// it would be written, refused with the violations the scanner names.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Secrets`] carrying the findings, when there are any.
    fn scanned_text(yaml: String) -> Result<String, CassetteError> {
        let violations = scan_for_secrets(&yaml);
        if violations.is_empty() {
            Ok(yaml)
        } else {
            Err(CassetteError::Secrets(violations))
        }
    }

    /// Whether `yaml` is a cassette a reader takes back.
    ///
    /// Both readers of a cassette refuse a file past
    /// [`CassetteFile::READ_LIMIT`], so a publication past the bound would
    /// replace a fixture nothing can replay. Only the paths that put text on
    /// a disk ask: a capture handed over in memory is no file, and its
    /// weight is no reason to refuse it.
    ///
    /// # Errors
    ///
    /// [`CassetteError::TooLarge`] naming the size and the bound, when the
    /// text is past it.
    fn within_the_bound(yaml: &str) -> Result<(), CassetteError> {
        let size = u64::try_from(yaml.len()).unwrap_or(u64::MAX);
        if size > CassetteFile::READ_LIMIT {
            return Err(CassetteError::TooLarge {
                size,
                limit: CassetteFile::READ_LIMIT,
            });
        }
        Ok(())
    }

    /// The text a publication writes: the scrubbed file, serialized and
    /// read the way a reader would take it back.
    ///
    /// Everything a cassette on a disk has to pass — it serializes, its text
    /// stays within [`CassetteFile::READ_LIMIT`], and it carries no secret —
    /// in the order the errors are cheapest to report: the serialization,
    /// then the size, then the scan, since scanning text nobody may write is
    /// work thrown away.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Parse`] when the file does not serialize;
    /// [`CassetteError::TooLarge`] when its text exceeds
    /// [`CassetteFile::READ_LIMIT`];
    /// [`CassetteError::Secrets`] when the text still carries a secret.
    fn published_yaml(file: &CassetteFile) -> Result<String, CassetteError> {
        let yaml = file.to_yaml()?;
        Self::within_the_bound(&yaml)?;
        Self::scanned_text(yaml)
    }
}

/// `path` as the filesystem spells it, so that two spellings of one file
/// compare equal.
///
/// The canonical path once the file exists, which is what the recorder
/// compares destinations by. The path as given when the filesystem will not
/// say — a file not there yet, or a platform that cannot — so a destination
/// is never mistaken for unpublished merely because it could not be resolved.
fn resolved(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// What a [`Recorder`] holds, under one lock.
///
/// The exchanges so far and the count of those the capture refused or lost,
/// in one structure so that a snapshot reads both together. Every field
/// changes under the recorder's `capture` mutex and nowhere else.
#[derive(Debug)]
struct Capture {
    /// The exchanges so far, in order.
    ///
    /// Unscrubbed as recorded; [`Recorder::finish`] scrubs the set into a
    /// file. Pushed by the task that served each exchange, cloned by every
    /// snapshot.
    interactions: Vec<Interaction>,

    /// The exchanges refused or lost so far, for the write to refuse an
    /// incomplete capture.
    ///
    /// Counted through [`Recorder::refuse_exchange`] as a recording
    /// transport refuses a binary body or loses an exchange the carrier
    /// failed to finish; the live exchange those belong to goes on, so only
    /// this count says the capture grew a hole. Kept beside the exchanges so
    /// a snapshot reads both at once.
    refused: usize,
}

impl Capture {
    /// Count an exchange the capture lost.
    ///
    /// Saturating, since a count nobody can overflow is not worth a panic
    /// path in a recorder. Called under the capture's lock, beside the
    /// exchanges it is counted against.
    fn refuse(&mut self) {
        self.refused = self.refused.saturating_add(1);
    }
}

/// The file [`Recorder::write`] stages a cassette in, created for one
/// publication and never shared.
///
/// A hidden directory beside the target under a short name of its own — the
/// process id and a counter, never the target's name, so no length limit on
/// the target can make the staging name too long — created exclusively, and
/// owner-only from the moment it exists where the platform has such a mode,
/// open to whoever the parent is open to where it has none, with the staged
/// file inside it and the handle to that file kept.
/// Reservation,
/// write, rename, and cleanup all act on entries only this writer can reach:
/// the bytes go through the handle that reserved the file, the rename moves
/// the file out of a directory nobody else names, and the cleanup removes the
/// directory and nothing else, disarmed once the rename has taken the file.
/// So a write never touches a file it did not create, two writers never share
/// a staging entry, and a failed write leaves nothing behind. The rename that
/// publishes it stays on one filesystem, so a reader never sees a partial
/// cassette.
#[derive(Debug)]
struct StagingFile {
    /// The staging directory, ours alone until the cleanup.
    ///
    /// Created exclusively beside the target by [`create`](Self::create). It
    /// is removed by `drop` with whatever is inside it, unless the rename took
    /// the file and [`persist`](Self::persist) removed the empty directory.
    directory: PathBuf,

    /// The staged file's path, inside the staging directory, until the rename
    /// takes it.
    ///
    /// A name nobody else spells, in a directory nobody else names. The
    /// rename that publishes it takes it from here.
    path: PathBuf,

    /// The handle the exclusive create returned, kept through the write.
    ///
    /// Owned from reservation to publication. What is written is the file
    /// that was reserved, and nothing that arrived at its path since.
    handle: std::fs::File,

    /// Whether the rename has published the file, which disarms the cleanup.
    ///
    /// Set by [`persist`](Self::persist) once the rename succeeds. After
    /// that there is nothing of this writer's left to remove.
    published: bool,
}

impl StagingFile {
    /// Create the staging file beside `target`, in a directory of its own.
    ///
    /// The directory's name carries the process id and a counter, and it is
    /// created exclusively, so no two writers share one and an existing
    /// entry is never opened: a name already taken is skipped, never reused.
    /// Its mode is set at creation and never after, so no reader enters it by
    /// the process's umask. The file inside is created exclusively in turn.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Io`] when the directory or the file cannot be created,
    /// or when every staging name tried is already taken.
    fn create(target: &Path) -> Result<Self, CassetteError> {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let beside = target
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        for _ in 0..64 {
            let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
            let directory =
                beside.join(format!(".cassette-{}.{serial}.staging", std::process::id()));
            match create_private_dir(&directory) {
                Ok(()) => return Self::inside(directory),
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
        }
        Err(CassetteError::Io(std::io::Error::other(
            "every staging name beside the cassette was already taken",
        )))
    }

    /// The staged file, created exclusively inside `directory`.
    ///
    /// Named `staged`, which only this writer reaches: the directory around
    /// it is this writer's alone.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Io`] when the file cannot be created; the directory is
    /// removed again.
    fn inside(directory: PathBuf) -> Result<Self, CassetteError> {
        let path = directory.join("staged");
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(handle) => Ok(Self {
                directory,
                path,
                handle,
                published: false,
            }),
            Err(error) => {
                let _unused = std::fs::remove_dir(&directory);
                Err(error.into())
            }
        }
    }

    /// Write `bytes` through the reserved handle and rename the file over
    /// `target`.
    ///
    /// The rename is the publication: a reader of `target` sees either the
    /// previous file or the whole of the new one, never a part. The directory
    /// the file left is empty and ours, and goes with it.
    ///
    /// # Errors
    ///
    /// [`CassetteError::Io`] when the write or the rename fails; the staging
    /// directory is removed again, and `target` is as it was.
    fn persist(mut self, target: &Path, bytes: &[u8]) -> Result<(), CassetteError> {
        self.handle.write_all(bytes)?;
        std::fs::rename(&self.path, target)?;
        self.published = true;
        let _unused = std::fs::remove_dir(&self.directory);
        Ok(())
    }
}

impl Drop for StagingFile {
    /// Remove the staging directory, unless the rename has already taken the
    /// file.
    ///
    /// Only an unpublished directory is this writer's to remove. A published
    /// file has left it, and whatever is there since is not ours.
    fn drop(&mut self) {
        if !self.published {
            let _unused = std::fs::remove_dir_all(&self.directory);
        }
    }
}

/// Create `path` as a directory only the owner can enter, from the moment it
/// exists.
///
/// The staged cassette is the session's text before anyone has reviewed it,
/// so the directory around it is owner-only by construction rather than by
/// the process's umask: the mode is set at creation, never after, so there is
/// no window in which the entry is readable and empty. An entry already there
/// is reported as it is by an exclusive create, for the caller to skip.
///
/// # Errors
///
/// [`std::io::Error`] when the directory cannot be created — an entry already
/// there included, as [`ErrorKind::AlreadyExists`] — and nothing is created
/// on any other failure.
#[cfg(unix)]
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    std::fs::DirBuilder::new().mode(0o700).create(path)
}

/// Create `path` as a directory, on a platform with no owner-only mode to set.
///
/// The directory inherits its parent's permissions, and so does the staged
/// cassette inside it: an account the parent grants read access to can read
/// the session's text before anyone has reviewed it. A host on such a
/// platform records into a directory only its own account can read.
///
/// # Errors
///
/// [`std::io::Error`] when the directory cannot be created, an entry already
/// there included.
#[cfg(not(unix))]
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir(path)
}

/// The request body as the `when` side records it: its text, and an explicit
/// empty string when there are no bytes at all.
///
/// A recording never omits the request body, because an omitted `body` is
/// the format's spelling for "any body" — the looseness a hand-written
/// fixture may want and a recording must never assume, since a request that
/// grew a body would replay the old response. An empty body is recorded as
/// the empty string and matched byte for byte like any other.
///
/// # Errors
///
/// [`CassetteError::BinaryBody`] when the bytes are not UTF-8.
fn request_text(bytes: &[u8]) -> Result<String, CassetteError> {
    std::str::from_utf8(bytes)
        .map(str::to_string)
        .map_err(|_| CassetteError::BinaryBody)
}

/// `bytes` as the response text a cassette keeps: `Some` for non-empty UTF-8,
/// `None` for an empty body.
///
/// An empty response body is `None`, the format's spelling for no body at
/// all; responses are served and never matched, so nothing turns on the
/// difference, and a request body is spelled by [`request_text`] instead.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_staging_file_removes_only_what_it_did_not_publish() {
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let target = directory.path().join("cassette.yaml");
        let unpublished = StagingFile::create(&target).expect("a staging file creates");
        let staging_directory = unpublished.directory.clone();
        assert!(
            staging_directory.is_dir(),
            "the staged file lives in a directory of its own"
        );
        drop(unpublished);
        assert!(
            !staging_directory.exists(),
            "dropped unpublished, the whole staging directory goes"
        );

        let mut published = StagingFile::create(&target).expect("a staging file creates");
        published.published = true;
        let arrived = published.directory.join("someone-else's");
        std::fs::write(&arrived, "not ours").expect("a file arrives in the staging directory");
        drop(published);
        assert_eq!(
            std::fs::read_to_string(&arrived).expect("it reads"),
            "not ours",
            "once published the cleanup is disarmed: whatever is in the staging directory is not ours to remove"
        );
    }

    /// A minimal text exchange's request, for a capture that needs only bytes.
    fn text_request() -> TransportRequest {
        TransportRequest {
            method: crate::transport::Method::Post,
            url: "https://example.test/v1".to_string(),
            headers: Vec::new(),
            body: b"{}".to_vec(),
            deadline: None,
        }
    }

    #[test]
    fn a_write_after_a_refusal_counted_on_another_thread_is_refused_and_leaves_the_earlier_cassette_as_it_was()
     {
        // The control is a clean write before any refusal, on this thread.
        // Then, per round, another thread refuses an exchange and records a
        // text exchange after it, and hands the round over; the write that
        // follows must be refused and must leave the control cassette as it
        // was. The hand-over fixes the order — the refusal and the exchange
        // after it always land before the write — so what this pins is that a
        // refusal counted on another thread refuses every later write and
        // publishes nothing after it; that the count and the snapshot are read
        // together when a write races a refusal is the next test's to disturb.
        let recorder = Recorder::new("openai");
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let path = directory.path().join("capture.yaml");
        let request = text_request();
        recorder
            .record(&request, 200, &[], b"before any refusal")
            .expect("a text exchange records");
        recorder
            .write(&path)
            .expect("a capture with no refusal publishes");
        let control = std::fs::read_to_string(&path).expect("the control cassette reads");
        assert!(
            control.contains("before any refusal"),
            "the control is a published cassette: {control}"
        );

        let rounds = 64;
        let recorder = &recorder;
        let request = &request;
        let (exchanged, refused) = std::thread::scope(|scope| {
            let (handed_over, round) = std::sync::mpsc::channel::<()>();
            let worker = scope.spawn(move || {
                for _ in 0..rounds {
                    recorder.refuse_exchange();
                    recorder
                        .record(request, 200, &[], b"text after a refusal")
                        .expect("a text exchange records after a refusal");
                    handed_over
                        .send(())
                        .expect("the writer is listening for the round");
                }
            });
            let mut refused = 0;
            for _ in 0..rounds {
                round.recv().expect("the worker hands every round over");
                refused += usize::from(matches!(
                    recorder.write(&path),
                    Err(CassetteError::IncompleteCapture { .. })
                ));
            }
            worker.join().expect("the worker did not panic");
            (rounds, refused)
        });
        assert_eq!(
            recorder.refusals(),
            exchanged,
            "every round refused one exchange"
        );
        assert_eq!(
            refused, exchanged,
            "every write after a refusal is refused, whatever thread it ran on"
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("the published cassette reads"),
            control,
            "and nothing recorded after a refusal was ever published"
        );
    }

    #[test]
    fn a_write_racing_a_refusal_never_publishes_the_exchange_recorded_after_it() {
        // Here nothing orders the refusal and the exchange recorded after it
        // against a write on another thread: a barrier releases both at once,
        // and the scheduler decides. The control is deterministic — a clean
        // write before the race must publish, which is the Ok path read back
        // — and the racing rounds assert only what holds under every
        // interleaving: a write that answers Ok read the refusal count and
        // the exchanges under one lock, so the file it published carries the
        // clean exchange and never the one recorded after the refusal. A
        // round the writer loses is a refusal, which the test above pins,
        // so a run in which the writer wins none is a valid outcome and not
        // a failure: nothing here asks the scheduler for an outcome.
        let rounds = 256;
        let mut published = 0;
        for _ in 0..rounds {
            let directory = tempfile::tempdir().expect("a scratch directory writes");
            let path = directory.path().join("capture.yaml");
            let recorder = Recorder::new("openai");
            let request = text_request();
            recorder
                .record(&request, 200, &[], b"before any refusal")
                .expect("a text exchange records");
            recorder
                .write(&path)
                .expect("the control write, before any refusal, publishes");
            let control = std::fs::read_to_string(&path).expect("the control cassette reads");
            assert!(
                control.contains("before any refusal"),
                "the Ok path is read back on the control: {control}"
            );
            let start = std::sync::Barrier::new(2);
            let published_round = std::thread::scope(|scope| {
                let worker = scope.spawn(|| {
                    start.wait();
                    recorder.refuse_exchange();
                    recorder
                        .record(&request, 200, &[], b"text after a refusal")
                        .expect("a text exchange records after a refusal");
                });
                start.wait();
                let ok = recorder.write(&path).is_ok();
                worker.join().expect("the worker did not panic");
                ok
            });
            if published_round {
                published += 1;
                let text = std::fs::read_to_string(&path).expect("the published cassette reads");
                assert!(
                    text.contains("before any refusal") && !text.contains("text after a refusal"),
                    "a write that answered Ok published the clean exchange alone: {text}"
                );
            }
            assert_eq!(recorder.refusals(), 1, "the worker refused one exchange");
        }
        assert!(
            published <= rounds,
            "a racing round publishes or is refused, and nothing else: {published} of {rounds}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_staging_directory_is_owner_only_from_the_moment_it_exists() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let target = directory.path().join("cassette.yaml");
        let staging = StagingFile::create(&target).expect("a staging file creates");
        let mode = std::fs::metadata(&staging.directory)
            .expect("the staging directory is there")
            .permissions()
            .mode();
        assert_eq!(
            mode & 0o077,
            0,
            "owner-only: no group or other bit, whatever the umask would have given a plain create_dir"
        );
    }

    fn request() -> TransportRequest {
        TransportRequest {
            method: crate::transport::Method::Post,
            url: "https://api.openai.com/v1/chat/completions".to_string(),
            headers: vec![Header::new("content-type", "application/json")],
            body: b"{}".to_vec(),
            deadline: None,
        }
    }

    #[test]
    fn a_capture_past_the_readers_bound_is_refused_on_a_disk_and_taken_in_memory() {
        // Both readers of a cassette refuse a file past READ_LIMIT, so a
        // publication past it would replace the earlier fixture with one
        // nothing can replay — the writer refuses with the reader's own error
        // before it stages anything. The in-memory handoff is no file: the
        // same capture passes its scan and is handed over whole, and the
        // bound is the disk's to keep.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let path = directory.path().join("openai").join("huge.yaml");
        std::fs::create_dir_all(path.parent().expect("the path has a directory"))
            .expect("the provider directory creates");
        let earlier = Recorder::new("openai");
        earlier
            .record(&request(), 200, &[], b"the earlier run")
            .expect("a text exchange records");
        earlier.write(&path).expect("the earlier cassette writes");
        let original = std::fs::read(&path).expect("the earlier cassette reads");

        let recorder = Recorder::new("openai");
        let body = "x".repeat(usize::try_from(CassetteFile::READ_LIMIT).expect("fits a usize"));
        recorder
            .record(&request(), 200, &[], body.as_bytes())
            .expect("the oversized exchange records");
        let handed_over = recorder
            .finish_checked()
            .expect("a capture whose text is past the bound is still a capture in memory");
        assert_eq!(
            handed_over.interactions.len(),
            1,
            "the handoff hands the whole capture over, scanned and complete"
        );
        assert_eq!(
            handed_over.interactions[0]
                .then
                .body
                .as_deref()
                .map(str::len),
            Some(body.len()),
            "with the response body whole, however much text it is"
        );
        let written = recorder
            .write(&path)
            .expect_err("the write refuses the same capture");
        assert!(
            matches!(
                &written,
                CassetteError::TooLarge { size, limit }
                    if *size > CassetteFile::READ_LIMIT && *limit == CassetteFile::READ_LIMIT
            ),
            "with the reader's own error, naming the size and the bound: {written:?}"
        );
        assert_eq!(
            std::fs::read(&path).expect("the destination reads"),
            original,
            "the earlier fixture is byte for byte what it was"
        );
    }

    #[test]
    fn a_refused_capture_path_is_beside_the_destination_or_nothing() {
        let attempt = Attempt::new(Some(
            std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000),
        ));
        assert_eq!(
            attempt.as_str(),
            "1700000000000",
            "the stamp is the destination's mtime in millis"
        );
        assert_eq!(
            Attempt::new(None).as_str(),
            "none",
            "nothing at the destination stamps the attempt as such"
        );
        let refused = artifact_path(
            Path::new("/tmp/openai/run.yaml"),
            Artifact::Refused,
            &attempt,
        )
        .expect("a file path names a capture");
        assert_eq!(
            refused,
            Path::new("/tmp/openai/run.refused.1700000000000.yaml"),
            "beside the destination, with the attempt in the name"
        );
        assert_eq!(
            artifact_path(Path::new("/tmp/openai/run.yaml"), Artifact::Stale, &attempt),
            Some(Path::new("/tmp/openai/run.stale.1700000000000.yaml").to_path_buf()),
            "and the stale copy of one attempt spells the same stamp under its own kind"
        );
        for artifact in [Artifact::Refused, Artifact::Stale] {
            assert_eq!(
                artifact_path(Path::new("/"), artifact, &attempt),
                None,
                "the root has no stem to write beside"
            );
            assert_eq!(
                artifact_path(Path::new(".."), artifact, &attempt),
                None,
                "nor does a bare parent"
            );
        }
    }

    #[test]
    fn an_account_is_created_and_never_written_over_or_through_a_link() {
        // The account's name is chosen free, and the write still creates
        // rather than opens: a name taken between the two — another session's
        // account, or a link standing there — leaves the refusal with no
        // account, never a truncated record nor a file written wherever the
        // link pointed.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let parent = directory.path().join("openai");
        std::fs::create_dir_all(&parent).expect("the provider directory creates");
        let path = parent.join("run.yaml");
        let recorder = Recorder::new("openai");
        recorder
            .record(&request(), 200, &[], b"today's answer")
            .expect("the exchange records");
        recorder.refuse_exchange();
        let error = CassetteError::IncompleteCapture { refused: 1 };
        let attempt = Attempt::unclaimed(&path);
        let target =
            artifact_path(&path, Artifact::Refused, &attempt).expect("the destination has a stem");
        std::fs::write(&target, b"another session's account").expect("the name is taken");
        assert_eq!(
            recorder.write_refused_capture(&path, &error, &attempt),
            None,
            "a name already taken leaves this refusal no account"
        );
        assert_eq!(
            std::fs::read(&target).expect("the account reads"),
            b"another session's account",
            "and the record that was there is untouched, not truncated"
        );

        #[cfg(unix)]
        {
            let redirected = directory.path().join("redirected.yaml");
            let linked_path = parent.join("linked.yaml");
            let linked = Recorder::new("openai");
            linked
                .record(&request(), 200, &[], b"today's answer")
                .expect("the exchange records");
            linked.refuse_exchange();
            let attempt = Attempt::unclaimed(&linked_path);
            let name = artifact_path(&linked_path, Artifact::Refused, &attempt)
                .expect("the destination has a stem");
            std::os::unix::fs::symlink(&redirected, &name).expect("a dangling link is planted");
            assert_eq!(
                linked.write_refused_capture(&linked_path, &error, &attempt),
                None,
                "a link standing at the name leaves this refusal no account"
            );
            assert!(
                !redirected.exists(),
                "and nothing is written wherever the link pointed"
            );
        }
    }

    #[test]
    fn a_refused_account_is_marked_so_no_reader_takes_it_for_a_cassette() {
        // The account is a record of what a refused session saw, not a
        // cassette: it lacks every exchange the session refused or lost. The
        // marker inside the file says so, and the reader refuses it by name
        // with the error a checked handoff gives an incomplete capture, so a
        // host that points replay at an account is told what it holds.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let parent = directory.path().join("openai");
        std::fs::create_dir_all(&parent).expect("the provider directory creates");
        let path = parent.join("run.yaml");
        let recorder = Recorder::new("openai");
        recorder
            .record(&request(), 200, &[], b"today's answer")
            .expect("the exchange records");
        recorder.refuse_exchange();
        let attempt = Attempt::unclaimed(&path);
        let error = CassetteError::IncompleteCapture { refused: 1 };
        let account = recorder
            .write_refused_capture(&path, &error, &attempt)
            .expect("the account is written");
        let text = std::fs::read_to_string(&account).expect("the account reads");
        let refused =
            CassetteFile::parse(&text, "openai").expect_err("an account is no cassette to replay");
        assert!(
            matches!(&refused, CassetteError::IncompleteCapture { refused: 1 }),
            "refused by name, with the count it was written for: {refused:?}"
        );

        let clean = Recorder::new("openai");
        clean
            .record(&request(), 200, &[], b"a clean answer")
            .expect("the exchange records");
        clean.write(&path).expect("the cassette publishes");
        let text = std::fs::read_to_string(&path).expect("the cassette reads");
        assert!(
            !text.contains("refusals"),
            "a cassette names no refusals: {text}"
        );
        assert!(
            CassetteFile::read(&path).is_ok(),
            "and reads back as the cassette it is"
        );
    }

    #[test]
    fn a_whole_capture_whose_publication_fails_is_marked_with_zero_refusals() {
        // A capture that lost nothing can still fail publication: with a
        // directory standing at the destination the rename cannot land,
        // while the sibling refused account is still writable. The account
        // then carries the zero it actually lost — the marker is there
        // either way, so the reader refuses it by name rather than nothing
        // said about a session whose publication failed; the clamp once
        // here reported a lost exchange that never happened.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let parent = directory.path().join("openai");
        std::fs::create_dir_all(&parent).expect("the provider directory creates");
        let path = parent.join("run.yaml");
        std::fs::create_dir(&path).expect("a directory stands at the destination");
        let recorder = Recorder::new("openai");
        recorder
            .record(&request(), 200, &[], b"today's answer")
            .expect("the exchange records");
        let (result, account) = recorder.write_or_retire(&path, |_, account, _| account);
        assert!(
            result.is_err(),
            "publication fails over a directory: {result:?}"
        );
        let account = account
            .expect("the retirement ran")
            .expect("the refused account is written");
        let text = std::fs::read_to_string(&account).expect("the account reads");
        let refused =
            CassetteFile::parse(&text, "openai").expect_err("an account is no cassette to replay");
        assert!(
            matches!(&refused, CassetteError::IncompleteCapture { refused: 0 }),
            "refused by name, with the zero it actually lost: {refused:?}"
        );
    }

    #[test]
    fn an_account_is_published_whole_or_not_at_all() {
        // The account is staged under a name of its own beside the
        // destination and linked into place once it is complete, so the name
        // an operator reads never holds half a file — whatever became of the
        // write — and a name already taken refuses the publication rather
        // than being replaced.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let target = directory.path().join("run.refused.1700000000000.yaml");
        assert!(
            publish_account(&target, b"the account"),
            "the account publishes"
        );
        assert_eq!(
            std::fs::read(&target).expect("the account reads"),
            b"the account",
            "whole, at the name the notice names"
        );
        let partial = directory
            .path()
            .join("run.refused.1700000000000.yaml.partial");
        assert!(
            std::fs::symlink_metadata(&partial).is_err(),
            "and the staging entry goes once the account is in place: {}",
            partial.display()
        );

        let taken = directory.path().join("taken.refused.1700000000000.yaml");
        std::fs::write(&taken, b"another session's account").expect("the name is taken");
        assert!(
            !publish_account(&taken, b"this session's account"),
            "a name already taken refuses the publication"
        );
        assert_eq!(
            std::fs::read(&taken).expect("the account reads"),
            b"another session's account",
            "and the record that was there is untouched"
        );
        let partial = directory
            .path()
            .join("taken.refused.1700000000000.yaml.partial");
        assert!(
            std::fs::symlink_metadata(&partial).is_err(),
            "with the staging entry cleaned up: {}",
            partial.display()
        );

        let blocked = directory.path().join("blocked.refused.1700000000000.yaml");
        std::fs::write(staging_name(&blocked), b"a write that never finished")
            .expect("a staging entry stands where this attempt would stage");
        assert!(
            !publish_account(&blocked, b"this session's account"),
            "a staging name already taken refuses the publication"
        );
        assert!(
            std::fs::symlink_metadata(&blocked).is_err(),
            "and nothing is put at the account's own name: {}",
            blocked.display()
        );
    }

    #[test]
    fn an_account_whose_write_fails_leaves_nothing_behind() {
        // Creating the account is half the job and the write is the other
        // half. A write that fails partway — the disk filling, the file past
        // a limit — takes the entry with it, so the refusal's notice never
        // disowns an account standing at its final name, and the next attempt
        // does not count a half-written one as a name already taken.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let target = directory.path().join("run.refused.1700000000000.yaml");
        std::fs::write(&target, b"").expect("the account's name is created");
        let read_only = std::fs::OpenOptions::new()
            .read(true)
            .open(&target)
            .expect("the account opens for reading alone");
        assert!(
            !finish_account(read_only, &target, b"an account that cannot be written"),
            "a write that fails claims no account"
        );
        assert!(
            std::fs::symlink_metadata(&target).is_err(),
            "and the entry it had created is gone, not left half-written"
        );
    }

    #[test]
    fn an_attempt_whose_stamp_is_taken_takes_the_next_free_serial() {
        // A fixture restored over the destination can carry the very
        // millisecond its moved-aside copy carries. A stamp derived from
        // the metadata alone would then name an artifact another attempt
        // already wrote: the refused account would be truncated over it,
        // and the move-aside would be refused because its target exists —
        // leaving the restored fixture at the destination, replayable. So
        // the name is allocated, over both artifact names at once.
        let directory = tempfile::tempdir().expect("a scratch directory writes");
        let path = directory.path().join("openai").join("run.yaml");
        std::fs::create_dir_all(path.parent().expect("the path has a directory"))
            .expect("the provider directory creates");
        std::fs::write(&path, b"a fixture").expect("the destination writes");
        let own = Attempt::new(
            std::fs::symlink_metadata(&path)
                .and_then(|metadata| metadata.modified())
                .ok(),
        );
        assert_eq!(
            Attempt::unclaimed(&path),
            own,
            "nothing is taken: the attempt keeps the destination's own stamp"
        );

        let stale =
            artifact_path(&path, Artifact::Stale, &own).expect("the destination has a stem");
        std::fs::write(&stale, b"an earlier attempt's copy").expect("the stale copy writes");
        let after_stale = Attempt::unclaimed(&path);
        assert_ne!(
            after_stale, own,
            "a stale copy already carries the stamp, so the next attempt takes another"
        );
        assert_eq!(
            after_stale.as_str(),
            format!("{}-2", own.as_str()),
            "the destination's stamp with the first serial free"
        );

        let refused =
            artifact_path(&path, Artifact::Refused, &own).expect("the destination has a stem");
        std::fs::write(&refused, b"an earlier attempt's account").expect("the account writes");
        let after_both = Attempt::unclaimed(&path);
        assert_eq!(
            after_both.as_str(),
            format!("{}-2", own.as_str()),
            "an account alone takes the stamp too, and both kinds are tested together"
        );
        let taken = artifact_path(&path, Artifact::Refused, &after_both)
            .expect("the destination has a stem");
        std::fs::write(&taken, b"a second attempt's account").expect("the account writes");
        let next = Attempt::unclaimed(&path);
        assert_eq!(
            next.as_str(),
            format!("{}-3", own.as_str()),
            "and a serial already taken is passed over"
        );
        for artifact in [Artifact::Refused, Artifact::Stale] {
            let named = artifact_path(&path, artifact, &next).expect("the destination has a stem");
            assert!(
                std::fs::symlink_metadata(&named).is_err(),
                "the allocated stamp names an artifact nothing has taken: {}",
                named.display()
            );
        }

        // A staging entry an interrupted write left behind is a name taken
        // too: the next attempt moves on to a stamp it can publish under.
        let blocked = directory.path().join("openai").join("blocked.yaml");
        std::fs::write(&blocked, b"a fixture").expect("the destination writes");
        let own = Attempt::new(
            std::fs::symlink_metadata(&blocked)
                .and_then(|metadata| metadata.modified())
                .ok(),
        );
        let partial = artifact_path(&blocked, Artifact::Refused, &own)
            .map(|named| staging_name(&named))
            .expect("the destination has a stem");
        std::fs::write(&partial, b"a write that never finished")
            .expect("a staging entry stands at the stamp");
        assert_ne!(
            Attempt::unclaimed(&blocked),
            own,
            "a staging entry standing at the stamp moves the next attempt on"
        );

        #[cfg(unix)]
        {
            // A dangling link is nothing to `exists`, so a stamp it stands at
            // would read as free and the write would follow it.
            let linked = directory.path().join("openai").join("linked.yaml");
            std::fs::write(&linked, b"a fixture").expect("the destination writes");
            let own = Attempt::new(
                std::fs::symlink_metadata(&linked)
                    .and_then(|metadata| metadata.modified())
                    .ok(),
            );
            let name = artifact_path(&linked, Artifact::Refused, &own)
                .expect("the destination has a stem");
            std::os::unix::fs::symlink(directory.path().join("nowhere.yaml"), &name)
                .expect("a dangling link is planted");
            assert_ne!(
                Attempt::unclaimed(&linked),
                own,
                "a name a dangling link stands at is taken, so the allocator passes it over"
            );
        }
    }
}
