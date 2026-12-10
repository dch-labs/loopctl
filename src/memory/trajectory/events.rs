//! Per-event ledger records — the event stream beside the per-run ledger.
//!
//! [`TrajectoryObserver`](super::TrajectoryObserver) writes one
//! [`TrajectoryRecord`](super::TrajectoryRecord) per run;
//! [`EventLedgerObserver`] writes one [`TrajectoryEvent`] per mapped
//! lifecycle callback, as a sibling `events.jsonl` in the same sink
//! directory. The two streams never mix lines — the per-run interchange
//! contract is untouched, and each file parses as one schema. Register
//! both observers on the same loop; the per-run record still comes only
//! from [`TrajectoryObserver`](super::TrajectoryObserver), so the two
//! compose without double-writing.
//!
//! # Quick Start
//!
//! ```
//! use loopctl::memory::trajectory::EventLedgerObserver;
//! use loopctl::observer::{LoopObserver, RunEndContext, RunStartContext};
//!
//! let dir = std::env::temp_dir().join(format!("events-doctest-{}", uuid::Uuid::new_v4()));
//! let observer = EventLedgerObserver::writing_to(dir.clone());
//! observer.on_run_start(&RunStartContext {
//!     session_id: uuid::Uuid::new_v4(),
//! });
//! observer.on_run_end(&RunEndContext::new(true, None, 0, 1));
//! observer.flush();
//!
//! let ledger = std::fs::read_to_string(dir.join("events.jsonl"))
//!     .expect("the events ledger exists after a flushed run");
//! assert_eq!(ledger.lines().count(), 2, "one line per mapped callback");
//! ```
//!
//! # Kinds
//!
//! Each line is `serde_json::to_string` of a [`TrajectoryEvent`],
//! fields in declaration order. `turn` is the context's turn number
//! for turn-scoped kinds and `null` for run-scoped ones.
//!
//! | kind | `turn` | `data` |
//! |------|--------|--------|
//! | `run.started` | `null` | `{}` |
//! | `run.ended` | `null` | `{success, error, total_turns, duration_ms, paused_at}` |
//! | `turn.started` | number | `{query}` — truncated to the observer's capture limit (default 2,000 characters) |
//! | `turn.ended` | number | `{success, error, duration_ms, input_tokens, output_tokens, stop_reason, prior_run, paused}` |
//! | `compaction` | `null` | `{tokens_before, tokens_after, tokens_saved, evicted_messages, reason}` |
//! | `fallback` | `null` | `{from, to}` |
//! | `model.switched` | `null` | `{from, to}` |
//! | `detection` | `null` | `{detector, pattern, repetitions}` or `{detector, action}` |
//! | `tool.call` | number | `{tool_call_id, tool}` |
//! | `tool.result` | number | `{tool_call_id, tool, result_hash, is_error, duration_ms}` |
//! | `gate.decision` | number | `{tool, args_digest, verdict, rule_id, rule_source, matched_pattern, reason, ts, call_id}` — the permission gate's verdict; joins the dispatch's `tool.call`/`tool.result` rows on `call_id`, which carries the same value their `tool_call_id` does |
//!
//! Two fields tell a pause and its resumption apart from an ordinary end:
//! `run.ended`'s `paused_at` is `null` for every end but a pause, where it
//! names the turn the run stopped after; `turn.ended`'s `prior_run` is
//! `true` only for the restored completion a run resumed from a checkpoint
//! settles — the prior run's turn, reported with the prior run's index;
//! and `turn.ended`'s `paused` is `true` only for a turn a pause cut short,
//! whose `success` reads `false` and whose `error` names the cancellation
//! although the turn is not a failure — the run's own `paused_at` tells
//! the two ends apart.
//!
//! # Numbering and correlation
//!
//! `run_id` is per-sink and monotonic from `1`; `seq` resets at each
//! `run.started`, which carries `seq = 1` — the event hub's numbering
//! discipline. The per-run ledger's `run_id` is its own minted uuid, so
//! cross-ledger correlation rides `session_id`, which both streams
//! carry. One observer serves at most one active run: a run start while
//! a run is still open warns once, steps the run id, and restarts the
//! sequence — attach one observer per concurrently running loop. A
//! run's end seals its stream: stray callbacks after it write nothing
//! until the next run start.
//!
//! # Excluded and reserved kinds
//!
//! v1 maps the eleven kinds above. Text and thinking deltas, `response`,
//! stream success/failure, `tool_call_received`, `pre_compaction`, and
//! `transport.fallback` are excluded — delta volume, the
//! reserved-for-`usage` per-turn accounting, pre-dispatch accumulation
//! that `tool.call` already covers, and the streaming-to-non-streaming
//! transport retry, which is mechanics rather than a run semantic (the
//! mapped `fallback` kind is the model fallback). `gate.decision`
//! maps the permission gate's per-call verdict (tool, argument
//! digest, rule provenance); `usage` remains a reserved label this
//! version does not emit. Stream success is *observed* without a line
//! of its own — a table-carrying observer remembers the served model
//! from it and stamps that model's cost onto the turn's `turn.ended`.
//!
//! # Reader tolerance
//!
//! The ledger is appended one complete line per record under a
//! truncate-back repair, so a torn line can only be the file's last. A
//! consumer treats an unparseable trailing line as end-of-record and
//! keeps everything before it; no loader ships with this module. An
//! unknown `kind` from a newer release deserializes to
//! [`Unknown`](TrajectoryEventKind::Unknown) rather than failing the
//! line, so an older reader keeps the envelope and `data`.
//!
//! # Trust scope
//!
//! Every event line carries its callback's content — user text (a
//! post-tool turn's `query` includes the prior tool result's text),
//! model output, tool inputs and tool-result metadata — so an events
//! ledger belongs to the same trust scope as the run it records. The
//! file is created owner-only (`0600`) on unix, matching the hardened
//! per-run ledger — defense in depth, not a trust boundary; the
//! permissions of an existing file remain the host's.

use std::path::PathBuf;
use std::sync::Mutex;

use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;

use crate::error::recover_guard;
use crate::observer::{
    CompactedContext, ConvergenceDetectedContext, FallbackContext, GateDecisionContext,
    LoopDetectedContext, LoopObserver, ModelSwitchedContext, RunEndContext, RunStartContext,
    StreamContext, ToolPostContext, ToolPreContext, TurnEndContext, TurnStartContext,
};

use super::sink::{DEFAULT_QUEUE_CAPACITY, LedgerWriter};
use super::{DEFAULT_CAPTURE_LIMIT, millis, rfc3339_now, truncate_chars};

/// File name of the per-event ledger inside the sink directory.
///
/// Sits beside `trajectory.jsonl`; hosts locate a session's event
/// stream by joining the sink directory with this name.
const EVENTS_FILE: &str = "events.jsonl";

/// Which lifecycle moment one event line records.
///
/// One dotted JSON label per mapped callback; the reserved label
/// `usage` is not emitted in this version.
/// The enum is `#[non_exhaustive]`: a later kind widens it in a minor
/// release, so out-of-crate consumers match with a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum TrajectoryEventKind {
    /// A run began.
    ///
    /// The first event of each run; its `seq` is always `1`, because
    /// the observer resets its counter here.
    #[serde(rename = "run.started")]
    RunStarted,

    /// A run ended.
    ///
    /// The last event of a run, whatever its completion status.
    #[serde(rename = "run.ended")]
    RunEnded,

    /// A turn began.
    ///
    /// One per model call the run makes.
    #[serde(rename = "turn.started")]
    TurnStarted,

    /// A turn ended.
    ///
    /// Carries the turn's accounting in `data`.
    #[serde(rename = "turn.ended")]
    TurnEnded,

    /// A compaction pass completed.
    ///
    /// Fired after the pass, with its token facts in `data`.
    #[serde(rename = "compaction")]
    Compaction,

    /// The run fell back to another model.
    ///
    /// Names both models in `data`.
    #[serde(rename = "fallback")]
    Fallback,

    /// The active model was switched.
    ///
    /// Names the models involved in `data`.
    #[serde(rename = "model.switched")]
    ModelSwitched,

    /// Loop or convergence detection fired.
    ///
    /// The `detector` field of `data` says which.
    #[serde(rename = "detection")]
    Detection,

    /// A tool dispatch is about to run.
    ///
    /// The last event before the tool executes, carrying the dispatch
    /// identity.
    #[serde(rename = "tool.call")]
    ToolCall,

    /// A tool dispatch finished, as metadata.
    ///
    /// Carries the result hash, error flag, and duration — never the
    /// output text.
    #[serde(rename = "tool.result")]
    ToolResult,

    /// A permission gate decided about a tool call.
    ///
    /// One per gated dispatch: verdict, argument digest, and rule
    /// provenance in `data`, with the call id pairing it against the
    /// `tool.call` / `tool.result` lines.
    #[serde(rename = "gate.decision")]
    GateDecision,

    /// A kind this version does not know.
    ///
    /// Deserialization-only: a ledger written by a newer release may
    /// carry kinds this version has never heard of, and the fallback
    /// keeps the line parseable — envelope and `data` survive —
    /// instead of rejecting mid-file. The observer never emits it;
    /// serializing a hand-constructed `Unknown` is not part of the
    /// interchange.
    #[serde(other)]
    Unknown,
}

impl TrajectoryEventKind {
    /// The dotted JSONL label for this kind.
    ///
    /// Mirrors the serde renames on the variants; the serde labels are
    /// the contract, this accessor the ergonomic spelling, and the
    /// ordering pin keeps the two from drifting apart.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::RunStarted => "run.started",
            Self::RunEnded => "run.ended",
            Self::TurnStarted => "turn.started",
            Self::TurnEnded => "turn.ended",
            Self::Compaction => "compaction",
            Self::Fallback => "fallback",
            Self::ModelSwitched => "model.switched",
            Self::Detection => "detection",
            Self::ToolCall => "tool.call",
            Self::ToolResult => "tool.result",
            Self::GateDecision => "gate.decision",
            Self::Unknown => "unknown",
        }
    }
}

/// One event ledger line: a lifecycle moment, stamped and enveloped.
///
/// The payload [`EventLedgerObserver`] appends to `events.jsonl`. The
/// struct is `#[non_exhaustive]` so later widening stays additive;
/// fields serialize in declaration order, matching the module's
/// interchange table.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TrajectoryEvent {
    /// The event's per-run sequence number.
    ///
    /// `1` for the run's `run.started` and strictly increasing within
    /// the run; each run restarts at `1`.
    pub seq: u64,

    /// When the event was recorded, RFC 3339 in UTC.
    ///
    /// Rendered from the system clock at mapping time, whole-second
    /// resolution, `Z`-suffixed.
    pub ts: String,

    /// The run the event belongs to, per-sink and monotonic from `1`.
    ///
    /// Steps at each `run.started` and never resets within an
    /// observer's lifetime. The per-run ledger's `run_id` is a
    /// different, uuid-shaped identifier — correlate the two streams
    /// by `session_id`.
    pub run_id: u64,

    /// The run's session id, remembered from its start.
    ///
    /// The bridge between the per-run and per-event ledgers: both
    /// streams carry the same value for the same run.
    pub session_id: String,

    /// The turn the event belongs to, when the kind is turn-scoped.
    ///
    /// `null` for run-scoped kinds (`run.*`, `compaction`, `fallback`,
    /// `model.switched`, `detection`).
    pub turn: Option<usize>,

    /// Which lifecycle moment this line records.
    ///
    /// One of the eleven emitted kinds; the module's interchange
    /// table holds the `data` shape each one carries.
    pub kind: TrajectoryEventKind,

    /// The kind-specific payload.
    ///
    /// One object shape per kind, documented in the module's
    /// interchange table; unknown fields are tolerated when
    /// deserializing.
    pub data: Value,
}

/// The stream's position, mutated under the observer's lock.
///
/// Carries everything one line's envelope needs that the callback
/// itself cannot supply: the remembered session, the current run's id
/// and sequence, and whether that run is still open.
#[derive(Default)]
struct ObserverState {
    /// The run's session id, remembered from its start.
    ///
    /// Set at each run start; consulted for every line's envelope. A
    /// callback arriving while no run is open is ignored, mirroring
    /// the per-run observer's discipline before the first start and
    /// after every end.
    session_id: Option<String>,

    /// The current run's id, per-sink and monotonic.
    ///
    /// Steps at each run start; the first run is `1`.
    run_id: u64,

    /// The current run's sequence counter.
    ///
    /// Reset to zero at each run start, so `run.started` carries
    /// `seq = 1`.
    seq: u64,

    /// Whether a run is open — started without its `run.ended` yet.
    ///
    /// The gate every mapped callback passes: a run start while this
    /// is `true` breaks the one-active-run contract (it warns once,
    /// steps the run id, and restarts the sequence), and once a run
    /// has ended this flag seals the stream until the next start.
    run_open: bool,

    /// The model the current turn's stream served, when known.
    ///
    /// Remembered from each `on_stream_success` — the callback that
    /// names the model actually serving — so the turn's `turn.ended`
    /// stamp prices under the right family. Cleared at run start and
    /// again at every turn start: a turn whose model call failed never
    /// inherits the previous turn's model, and prices nothing — its
    /// `cost` says null with a note instead.
    current_model: Option<String>,
}

/// The per-event ledger observer — one JSONL line per mapped callback.
///
/// Register it beside [`TrajectoryObserver`](super::TrajectoryObserver)
/// on the same loop: the per-run record still comes only from that
/// observer, this one owns the sibling `events.jsonl` stream, and the
/// two never write each other's lines. Delivery is best-effort through
/// the same bounded queue as the per-run ledger — a slow or failing
/// sink drops the oldest queued line with a warning and never blocks or
/// fails a run.
pub struct EventLedgerObserver {
    /// The events ledger's background writer.
    ///
    /// All filesystem work happens on the writer's worker thread; the
    /// last dropped reference drains and joins it.
    sink: LedgerWriter,

    /// The stream's position.
    ///
    /// Category 1 mutex: guarded by `recover_guard`, since a panicked
    /// holder's counters are discardable — the observer keeps
    /// listening either way.
    state: Mutex<ObserverState>,

    /// Maximum characters of query text kept per `turn.started` line.
    ///
    /// Applied when the line is stamped, so no event ever holds more
    /// than the limit regardless of query size. Defaults to the
    /// trajectory capture limit; hosts wanting parity with a tuned
    /// per-run observer set it through
    /// [`with_capture_limit`](Self::with_capture_limit).
    capture_limit: usize,

    /// The table turn-end cost stamps price through, when one is set.
    ///
    /// `None` leaves every line exactly as this ledger always wrote
    /// it — no cost field at all. A table adds the `cost` object to
    /// `turn.ended` lines (or `cost: null` plus a note when the turn's
    /// model is unpriced), stamped at capture so the line carries the
    /// prices it was computed under.
    prices: Option<std::sync::Arc<crate::pricing::PriceTable>>,
}

impl std::fmt::Debug for EventLedgerObserver {
    /// Renders the observer's observable state, not its events.
    ///
    /// Prints the sink directory and the current position — enough to
    /// identify an observer in a log line without dumping captured
    /// content.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = recover_guard(self.state.lock());
        f.debug_struct("EventLedgerObserver")
            .field("sink", &self.sink.dir().display().to_string())
            .field("run_id", &state.run_id)
            .field("seq", &state.seq)
            .field("run_open", &state.run_open)
            .field("capture_limit", &self.capture_limit)
            .field("prices", &self.prices.as_ref().map(|table| table.version()))
            .finish_non_exhaustive()
    }
}

impl EventLedgerObserver {
    /// Append each mapped callback as one event line under `dir`.
    ///
    /// The ledger lives at `<dir>/events.jsonl`; the directory is
    /// created best-effort on first write. Events are handed to a
    /// bounded background writer — see the type docs for the
    /// drop-oldest contract.
    #[must_use]
    pub fn writing_to(dir: impl Into<PathBuf>) -> Self {
        Self {
            sink: LedgerWriter::with_file(dir.into(), EVENTS_FILE, DEFAULT_QUEUE_CAPACITY, true),
            state: Mutex::new(ObserverState::default()),
            capture_limit: DEFAULT_CAPTURE_LIMIT,
            prices: None,
        }
    }

    /// Set the price table turn-end cost stamps price through.
    ///
    /// Without a table the ledger writes exactly the lines it always
    /// did — no cost field anywhere. With one, each `turn.ended` line
    /// carries a `cost` object — the per-class estimate in
    /// micro-dollars, the priced model family, the table version and
    /// pricing date, and a `stale` flag measured against the line's
    /// own date — or `cost: null` with a `cost_note` naming the model
    /// when the table does not price it. The stamp lands at capture,
    /// so a rollup of old lines reports the prices those runs actually
    /// ran under.
    #[must_use]
    pub fn with_price_table(mut self, table: std::sync::Arc<crate::pricing::PriceTable>) -> Self {
        self.prices = Some(table);
        self
    }

    /// Set the maximum characters of query text kept per
    /// `turn.started` line.
    ///
    /// Defaults to the trajectory capture limit (2,000 characters):
    /// the same default the per-run observer applies, so an unconfigured
    /// pair of observers truncates identically. Hosts that tune one
    /// ledger's bound should tune the other's to match.
    #[must_use]
    pub fn with_capture_limit(mut self, chars: usize) -> Self {
        self.capture_limit = chars;
        self
    }

    /// Block until every event accepted before this call has been written.
    ///
    /// Intended for tests and orderly shutdown: returns once the
    /// writer's queue is empty and no batch is mid-write.
    pub fn flush(&self) {
        self.sink.flush();
    }

    /// Stamp one event line and hand it to the writer.
    ///
    /// No-ops outside an open run — before the first run start and
    /// after a run's end: the stream records runs, and a callback
    /// outside one is not the stream's to keep. Serialization of the
    /// envelope is total in practice; the warn-and-drop arm mirrors
    /// the per-run ledger's best-effort contract anyway.
    fn append(
        &self,
        state: &mut ObserverState,
        kind: TrajectoryEventKind,
        turn: Option<usize>,
        data: Value,
    ) {
        if !state.run_open {
            return;
        }
        let Some(session_id) = state.session_id.clone() else {
            return;
        };
        state.seq = state.seq.saturating_add(1);
        let event = TrajectoryEvent {
            seq: state.seq,
            ts: rfc3339_now(),
            run_id: state.run_id,
            session_id,
            turn,
            kind,
            data,
        };
        match serde_json::to_string(&event) {
            Ok(line) => self.sink.enqueue(line),
            Err(error) => tracing::warn!(
                target: "loopctl::trajectory",
                error = %error,
                records_lost = 1,
                "event record could not be serialized; file output dropped"
            ),
        }
    }
}

impl LoopObserver for EventLedgerObserver {
    /// Returns `"event_ledger"`, the label observers report to hosts.
    ///
    /// Constant per implementation, so hosts can key observer routing
    /// on it.
    fn name(&self) -> &'static str {
        "event_ledger"
    }

    /// Opens a run: steps the id, resets the sequence, records the
    /// session.
    ///
    /// The first line of every run. A start while a run is still open
    /// breaks the one-active-run contract — it warns once, and the
    /// already-written lines stay while the id steps and the sequence
    /// restarts, the same visible restamp the event hub carries.
    fn on_run_start(&self, ctx: &RunStartContext) {
        let mut state = recover_guard(self.state.lock());
        if state.run_open {
            tracing::warn!(
                target: "loopctl::trajectory",
                "a run started before the previous run ended; the event ledger steps its run id \
                 and restarts its sequence — attach one observer per concurrently running loop"
            );
        }
        state.run_id = state.run_id.saturating_add(1);
        state.seq = 0;
        state.run_open = true;
        state.current_model = None;
        state.session_id = Some(ctx.session_id.to_string());
        self.append(
            &mut state,
            TrajectoryEventKind::RunStarted,
            None,
            run_started_data(),
        );
    }

    /// Closes the run with its completion facts.
    ///
    /// The run's last line; nothing further lands until the next run
    /// start opens a new id and sequence — stray callbacks after the
    /// end are dropped, exactly as the per-run observer drops them.
    fn on_run_end(&self, ctx: &RunEndContext) {
        let mut state = recover_guard(self.state.lock());
        self.append(
            &mut state,
            TrajectoryEventKind::RunEnded,
            None,
            run_ended_data(ctx),
        );
        state.run_open = false;
    }

    /// Records the turn's query, truncated to this observer's capture
    /// limit.
    ///
    /// One verbose turn cannot dominate the event stream; the default
    /// matches the per-run observer's, and
    /// [`with_capture_limit`](Self::with_capture_limit) tunes it.
    fn on_turn_start(&self, ctx: &TurnStartContext) {
        let mut state = recover_guard(self.state.lock());
        state.current_model = None;
        self.append(
            &mut state,
            TrajectoryEventKind::TurnStarted,
            Some(ctx.turn),
            turn_started_data(ctx, self.capture_limit),
        );
    }

    /// Remembers the turn's served model for its cost stamp.
    ///
    /// No line of its own — stream success is one of the excluded
    /// kinds — but a table-carrying observer needs the model the
    /// current turn is actually being served by (a fallback switch
    /// changes it mid-run), and this callback is the one place the
    /// engine names it per request. Without a table the callback is
    /// the default no-op and this override costs nothing.
    fn on_stream_success(&self, ctx: &StreamContext) {
        let mut state = recover_guard(self.state.lock());
        state.current_model = Some(ctx.model.clone());
    }

    /// Records the turn's accounting.
    ///
    /// Stop reason, token totals, duration, and — when a price table
    /// is installed — the turn's cost stamp land in `data`.
    fn on_turn_end(&self, ctx: &TurnEndContext) {
        let mut state = recover_guard(self.state.lock());
        let mut data = turn_ended_data(ctx);
        if let Some(table) = &self.prices {
            let as_of = rfc3339_now().get(0..10).unwrap_or_default().to_string();
            stamp_turn_cost(
                &mut data,
                table,
                state.current_model.as_deref(),
                ctx,
                &as_of,
            );
        }
        self.append(
            &mut state,
            TrajectoryEventKind::TurnEnded,
            Some(ctx.turn),
            data,
        );
    }

    /// Records a tool dispatch's identity, before it runs.
    ///
    /// Pairs with the dispatch's `tool.result` by `tool_call_id`.
    fn on_tool_pre(&self, ctx: &ToolPreContext) {
        let mut state = recover_guard(self.state.lock());
        self.append(
            &mut state,
            TrajectoryEventKind::ToolCall,
            Some(ctx.turn),
            tool_call_data(ctx),
        );
    }

    /// Records a tool dispatch's outcome, as metadata.
    ///
    /// The result hash, error flag, and duration — never the tool's
    /// output text; that rides the following turn's `query` when the
    /// engine feeds the result back.
    fn on_tool_post(&self, ctx: &ToolPostContext) {
        let mut state = recover_guard(self.state.lock());
        self.append(
            &mut state,
            TrajectoryEventKind::ToolResult,
            Some(ctx.turn),
            tool_result_data(ctx),
        );
    }

    /// Records a permission gate's decision about one call.
    ///
    /// The verdict, argument digest, and rule provenance; the `call_id`
    /// in `data` pairs the line with the dispatch's `tool.call` and
    /// `tool.result`.
    fn on_gate_decision(&self, ctx: &GateDecisionContext) {
        let mut state = recover_guard(self.state.lock());
        self.append(
            &mut state,
            TrajectoryEventKind::GateDecision,
            Some(ctx.turn),
            gate_decision_data(ctx),
        );
    }

    /// Records a completed compaction pass's token facts.
    ///
    /// Run-scoped: the line's `turn` is null.
    fn on_compaction(&self, ctx: &CompactedContext) {
        let mut state = recover_guard(self.state.lock());
        self.append(
            &mut state,
            TrajectoryEventKind::Compaction,
            None,
            compaction_data(ctx),
        );
    }

    /// Records a model fallback by name.
    ///
    /// Run-scoped: the line's `turn` is null.
    fn on_fallback(&self, ctx: &FallbackContext) {
        let mut state = recover_guard(self.state.lock());
        self.append(
            &mut state,
            TrajectoryEventKind::Fallback,
            None,
            switch_data(&ctx.from, &ctx.to),
        );
    }

    /// Records a model switch by name.
    ///
    /// Run-scoped: the line's `turn` is null.
    fn on_model_switched(&self, ctx: &ModelSwitchedContext) {
        let mut state = recover_guard(self.state.lock());
        self.append(
            &mut state,
            TrajectoryEventKind::ModelSwitched,
            None,
            switch_data(&ctx.from, &ctx.to),
        );
    }

    /// Records loop detection, named by its detector.
    ///
    /// The `data.detector` field distinguishes it from convergence
    /// detection under the one shared kind.
    fn on_loop_detected(&self, ctx: &LoopDetectedContext) {
        let mut state = recover_guard(self.state.lock());
        self.append(
            &mut state,
            TrajectoryEventKind::Detection,
            None,
            loop_detected_data(ctx),
        );
    }

    /// Records convergence detection, named by its detector.
    ///
    /// The `data.detector` field distinguishes it from loop detection
    /// under the one shared kind.
    fn on_convergence_detected(&self, ctx: &ConvergenceDetectedContext) {
        let mut state = recover_guard(self.state.lock());
        self.append(
            &mut state,
            TrajectoryEventKind::Detection,
            None,
            convergence_detected_data(ctx),
        );
    }
}

/// The `run.started` payload: the run's opening moment carries no
/// extra facts — the envelope already holds the identifiers.
///
/// The empty object keeps `data` a uniform, parseable object for
/// every kind.
fn run_started_data() -> Value {
    serde_json::json!({})
}

/// The `run.ended` payload from the run-end context.
///
/// The context's facts, verbatim: the run's success, error, turn count,
/// duration, and the turn it paused after — `null` for every other end.
fn run_ended_data(ctx: &RunEndContext) -> Value {
    serde_json::json!({
        "success": ctx.success,
        "error": ctx.error,
        "total_turns": ctx.total_turns,
        "duration_ms": ctx.duration_ms,
        "paused_at": ctx.paused_at,
    })
}

/// The `turn.started` payload: the query, bounded by the observer's
/// capture limit.
///
/// One field, through the shared truncation helper.
fn turn_started_data(ctx: &TurnStartContext, limit: usize) -> Value {
    serde_json::json!({
        "query": truncate_chars(&ctx.query, limit),
    })
}

/// The `turn.ended` payload from the turn-end context.
///
/// The stop reason serializes through its serde labels, matching the
/// run record's vocabulary.
fn turn_ended_data(ctx: &TurnEndContext) -> Value {
    serde_json::json!({
        "success": ctx.success,
        "error": ctx.error,
        "duration_ms": ctx.duration_ms,
        "input_tokens": ctx.input_tokens,
        "output_tokens": ctx.output_tokens,
        "stop_reason": ctx.stop_reason,
        "prior_run": ctx.prior_run,
        "paused": ctx.paused,
    })
}

/// Attach the turn's cost stamp to its `turn.ended` payload.
///
/// The capture-time half of the cost plane: the turn's usage classes
/// price through `table` under the model the turn's stream served,
/// and the line keeps the estimate it was computed under — per-class
/// micro-dollars, the priced family, the table's version and date,
/// and a `stale` flag measured against the line's own date. A model
/// the table does not price stamps `cost: null` with a note naming
/// it, and a turn with no recorded model (it never saw a successful
/// stream) says that instead — either way the line never carries a
/// guessed number.
fn stamp_turn_cost(
    data: &mut Value,
    table: &crate::pricing::PriceTable,
    model: Option<&str>,
    ctx: &TurnEndContext,
    as_of: &str,
) {
    let usage = turn_usage(ctx);
    let cost = model.and_then(|model| table.cost(model, usage));
    let stamp = match (model, cost) {
        (Some(_), Some(cost)) => serde_json::json!({
            "cost": {
                "total_usd_micro": cost.total_usd_micro,
                "input_usd_micro": cost.input_usd_micro,
                "output_usd_micro": cost.output_usd_micro,
                "cache_read_usd_micro": cost.cache_read_usd_micro,
                "cache_write_usd_micro": cost.cache_write_usd_micro,
                "model": cost.model,
                "table_version": cost.table_version,
                "pricing_updated": cost.pricing_updated,
                "stale": table.is_stale(as_of),
            }
        }),
        (Some(model), None) => serde_json::json!({
            "cost": Value::Null,
            "cost_note": format!("unpriced model: {model}"),
        }),
        (None, _) => serde_json::json!({
            "cost": Value::Null,
            "cost_note": "no served model recorded for this turn",
        }),
    };
    if let Some(stamp_object) = stamp.as_object()
        && let Some(data_object) = data.as_object_mut()
    {
        for (key, value) in stamp_object {
            data_object.insert(key.clone(), value.clone());
        }
    }
}

/// The turn's usage classes as one report, for pricing.
///
/// Rebuilt from the context's counters — the same figures the engine
/// reported, widened back from `u64` with saturation at `u32`'s top,
/// far past any real report.
fn turn_usage(ctx: &TurnEndContext) -> crate::stream::Usage {
    crate::stream::Usage::new(
        u32::try_from(ctx.input_tokens).unwrap_or(u32::MAX),
        u32::try_from(ctx.output_tokens).unwrap_or(u32::MAX),
    )
    .with_cached_input(u32::try_from(ctx.cached_input_tokens).unwrap_or(u32::MAX))
    .with_cache_write(u32::try_from(ctx.cache_write_tokens).unwrap_or(u32::MAX))
}

/// The `compaction` payload: the pass's payload-comparable token facts.
///
/// The telemetry deep view is the per-run ledger's; the event line
/// keeps the flat counts.
fn compaction_data(ctx: &CompactedContext) -> Value {
    serde_json::json!({
        "tokens_before": ctx.tokens_before,
        "tokens_after": ctx.tokens_after,
        "tokens_saved": ctx.tokens_saved,
        "evicted_messages": ctx.evicted_messages,
        "reason": ctx.reason,
    })
}

/// The `fallback`/`model.switched` payload: the names involved.
///
/// Shared by the two name-pairing kinds.
fn switch_data(from: &str, to: &str) -> Value {
    serde_json::json!({
        "from": from,
        "to": to,
    })
}

/// The loop-detection payload, named by its detector.
///
/// The `detector` string is the discriminator inside the shared
/// `detection` kind.
fn loop_detected_data(ctx: &LoopDetectedContext) -> Value {
    serde_json::json!({
        "detector": "loop",
        "pattern": ctx.pattern,
        "repetitions": ctx.repetitions,
    })
}

/// The convergence-detection payload, named by its detector.
///
/// The `detector` string is the discriminator inside the shared
/// `detection` kind.
fn convergence_detected_data(ctx: &ConvergenceDetectedContext) -> Value {
    serde_json::json!({
        "detector": "convergence",
        "action": ctx.action,
    })
}

/// The `tool.call` payload: the dispatch identity.
///
/// `ToolPreContext` carries no input — the model's input object is the
/// `tool_call_received` callback's, which v1 does not map.
fn tool_call_data(ctx: &ToolPreContext) -> Value {
    serde_json::json!({
        "tool_call_id": ctx.tool_call_id,
        "tool": ctx.tool,
    })
}

/// The `tool.result` payload: the dispatch outcome, as metadata.
///
/// Duration converts through the shared saturating-millis helper; no
/// output text, ever.
fn tool_result_data(ctx: &ToolPostContext) -> Value {
    serde_json::json!({
        "tool_call_id": ctx.tool_call_id,
        "tool": ctx.tool,
        "result_hash": ctx.result_hash,
        "is_error": ctx.is_error,
        "duration_ms": millis(ctx.duration),
    })
}

/// Build the `data` object for one gate-decision line.
///
/// The decision's own fields (tool, digest, verdict, rule provenance,
/// reason, engine-stamped ts) plus the `call_id` that pairs the line
/// with the dispatch's `tool.call` / `tool.result`.
fn gate_decision_data(ctx: &GateDecisionContext) -> Value {
    let mut data = serde_json::to_value(&ctx.decision)
        .unwrap_or_else(|_| serde_json::json!({"tool": ctx.decision.tool}));
    if let Some(object) = data.as_object_mut() {
        object.insert("call_id".to_string(), Value::String(ctx.call_id.clone()));
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::trajectory::TrajectoryObserver;

    /// A unique temporary ledger directory for one test.
    fn temp_dir(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("events-ledger-{label}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("temp dir created");
        dir
    }

    /// The parsed event lines of one observer's ledger.
    fn read_events(observer: &EventLedgerObserver) -> Vec<TrajectoryEvent> {
        observer.flush();
        let content = std::fs::read_to_string(observer.sink.dir().join(EVENTS_FILE))
            .expect("the events ledger exists after a flushed run");
        content
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("every ledger line parses as an event"))
            .collect()
    }

    /// A telemetry value for a constructed compaction context.
    fn compaction_telemetry() -> crate::compact::CompactTelemetry {
        let manager = crate::compact::ContextManager::new(std::sync::Arc::new(
            crate::compact::TruncatingCompactor::new(),
        ))
        .with_context_window(200_000);
        let pre = vec![crate::message::Message::user("a long conversation")];
        let post = vec![crate::message::Message::user("summary")];
        manager.build_telemetry(
            crate::compact::CompactReason::ThresholdExceeded,
            &pre,
            &post,
            Some("TruncatingCompactor"),
            std::time::Instant::now(),
        )
    }

    /// The exact `data` object each driven callback must produce.
    ///
    /// One entry per expected line, in call order — the ordering pin's
    /// interchange-table half; the serde labels `"ThresholdExceeded"`
    /// and `"EndTurn"` are the enums' default variant names.
    fn expected_event_datas() -> Vec<Value> {
        vec![
            serde_json::json!({}),
            serde_json::json!({"query": "fix the bug"}),
            serde_json::json!({"tool_call_id": "call_a", "tool": "echo"}),
            serde_json::json!({
                "tool": "echo",
                "args_digest": crate::tool::permission::GateDecision::args_digest(
                    &serde_json::json!({"path": "/tmp/x", "limit": 10})
                ),
                "verdict": "allow",
                "rule_id": "middleware",
                "rule_source": "middleware",
                "matched_pattern": null,
                "reason": null,
                "ts": 0,
                "call_id": "call_a",
            }),
            serde_json::json!({
                "tool_call_id": "call_a",
                "tool": "echo",
                "result_hash": 7,
                "is_error": false,
                "duration_ms": 3,
            }),
            serde_json::json!({
                "tokens_before": 100,
                "tokens_after": 40,
                "tokens_saved": 60,
                "evicted_messages": 1,
                "reason": "ThresholdExceeded",
            }),
            serde_json::json!({"from": "primary", "to": "backup"}),
            serde_json::json!({"from": "primary", "to": "backup"}),
            serde_json::json!({
                "detector": "loop",
                "pattern": "echo three times",
                "repetitions": 3,
            }),
            serde_json::json!({"detector": "convergence", "action": "stop"}),
            serde_json::json!({
                "success": true,
                "error": null,
                "duration_ms": 5,
                "input_tokens": 10,
                "output_tokens": 5,
                "stop_reason": "EndTurn",
                "prior_run": false,
                "paused": false,
            }),
            serde_json::json!({
                "success": true,
                "error": null,
                "total_turns": 1,
                "duration_ms": 5,
                "paused_at": null,
            }),
            serde_json::json!({}),
            serde_json::json!({
                "success": false,
                "error": null,
                "total_turns": 0,
                "duration_ms": 1,
                "paused_at": null,
            }),
        ]
    }

    #[test]
    fn event_records_land_in_ledger_in_order() {
        let observer = EventLedgerObserver::writing_to(temp_dir("ordered"));
        let session_id = uuid::Uuid::new_v4();
        let telemetry = compaction_telemetry();

        observer.on_run_start(&RunStartContext { session_id });
        observer.on_turn_start(&TurnStartContext {
            turn: 0,
            query: "fix the bug".to_string(),
        });
        observer.on_tool_pre(&ToolPreContext {
            prior_run: false,
            turn: 0,
            tool: "echo".to_string(),
            tool_call_id: "call_a".to_string(),
        });
        observer.on_gate_decision(&GateDecisionContext {
            turn: 0,
            call_id: "call_a".to_string(),
            decision: crate::tool::permission::GateDecision::new(
                "echo",
                crate::tool::permission::GateVerdict::Allow,
                "middleware",
                crate::tool::permission::GateRuleSource::Middleware,
            )
            .for_args(&serde_json::json!({"path": "/tmp/x", "limit": 10})),
        });
        observer.on_tool_post(&ToolPostContext {
            prior_run: false,
            tool_call_id: "call_a".to_string(),
            turn: 0,
            tool: "echo".to_string(),
            result_hash: Some(7),
            is_error: false,
            duration: std::time::Duration::from_millis(3),
            display_hint: None,
        });
        observer.on_compaction(&CompactedContext {
            tokens_before: 100,
            tokens_after: 40,
            tokens_saved: 60,
            reason: crate::compact::CompactReason::ThresholdExceeded,
            evicted_messages: 1,
            telemetry,
            stage: None,
        });
        observer.on_fallback(&FallbackContext {
            from: "primary".to_string(),
            to: "backup".to_string(),
        });
        observer.on_model_switched(&ModelSwitchedContext {
            from: "primary".to_string(),
            to: "backup".to_string(),
        });
        observer.on_loop_detected(&LoopDetectedContext {
            pattern: "echo three times".to_string(),
            repetitions: 3,
        });
        observer.on_convergence_detected(&ConvergenceDetectedContext {
            action: "stop".to_string(),
        });
        observer.on_turn_end(&TurnEndContext {
            paused: false,
            prior_run: false,
            turn: 0,
            success: true,
            error: None,
            duration_ms: 5,
            input_tokens: 10,
            output_tokens: 5,
            cached_input_tokens: 0,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
            stop_reason: crate::stream::StreamStopReason::EndTurn,
            context_tokens: 10,
            context_window: None,
            history: std::sync::Arc::new(Vec::new()),
        });
        observer.on_run_end(&RunEndContext::new(true, None, 1, 5));
        observer.on_run_start(&RunStartContext { session_id });
        observer.on_run_end(&RunEndContext::new(false, None, 0, 1));

        let events = read_events(&observer);
        let kinds: Vec<&str> = events.iter().map(|e| e.kind.label()).collect();
        assert_eq!(
            kinds,
            vec![
                "run.started",
                "turn.started",
                "tool.call",
                "gate.decision",
                "tool.result",
                "compaction",
                "fallback",
                "model.switched",
                "detection",
                "detection",
                "turn.ended",
                "run.ended",
                "run.started",
                "run.ended",
            ],
            "the ledger must carry exactly the mapped callbacks, in call order"
        );
        let seqs: Vec<u64> = events.iter().map(|e| e.seq).collect();
        assert_eq!(
            seqs,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2],
            "each run's events must number from 1 in call order"
        );
        let run_ids: Vec<u64> = events.iter().map(|e| e.run_id).collect();
        assert_eq!(
            run_ids,
            vec![1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2],
            "the second run must carry the next per-sink run id"
        );
        assert!(
            events
                .iter()
                .all(|e| e.session_id == session_id.to_string()),
            "every line must carry the run's session id — the cross-ledger bridge"
        );
        assert!(
            events.iter().all(|e| e.turn.is_none() || e.turn == Some(0)),
            "turn-scoped lines carry the context's turn and run-scoped lines carry null"
        );
        assert_eq!(
            events[1].data,
            serde_json::json!({"query": "fix the bug"}),
            "turn.started carries the query"
        );
        assert_eq!(
            events[2].data,
            serde_json::json!({"tool_call_id": "call_a", "tool": "echo"}),
            "tool.call carries the dispatch identity"
        );
        assert_eq!(
            events[3].data.get("call_id"),
            events[2].data.get("tool_call_id"),
            "a gate.decision line joins its dispatch's tool.call/tool.result rows — \
             call_id here carries the value their tool_call_id does"
        );
        let datas: Vec<Value> = events.iter().map(|e| e.data.clone()).collect();
        assert_eq!(
            datas,
            expected_event_datas(),
            "every kind's data object must match the module's interchange table exactly — a \
             field rename or drop in any payload helper must fail here, not in a consumer"
        );
    }

    #[test]
    fn the_kinds_table_lists_every_emitted_kind_and_nothing_else() {
        let source = include_str!("events.rs");
        let enum_body = source
            .split_once("pub enum TrajectoryEventKind")
            .expect("the kind enum lives in this file")
            .1;
        let enum_body = enum_body
            .split_once('}')
            .expect("the enum body closes before any nested brace")
            .0;
        let mut emitted: Vec<&str> = enum_body
            .lines()
            .filter_map(|line| line.trim().strip_prefix("#[serde(rename = \""))
            .filter_map(|rest| rest.strip_suffix("\")]"))
            .collect();
        assert!(
            !emitted.is_empty(),
            "the scan must find the emitted kinds in the enum"
        );

        let mut table: Vec<&str> = source
            .lines()
            .filter_map(|line| line.trim_start().strip_prefix("//! | `"))
            .filter_map(|rest| rest.split('`').next())
            .collect();
        assert!(!table.is_empty(), "the scan must find the kinds table");

        emitted.sort_unstable();
        table.sort_unstable();
        assert_eq!(
            emitted, table,
            "the module's interchange table is the schema contract a consumer implements \
             against — every emitted kind needs a row, and a row needs an emitting kind"
        );
    }

    #[test]
    fn per_run_record_stays_backward_compatible() {
        let legacy = concat!(
            r#"{"session_id":"s-1","run_id":"r-1","outcome":"partial","#,
            r#""started_at":"2026-08-31T12:00:00Z","duration_ms":4200,"total_turns":1,"#,
            r#""token_summary":{"input_tokens":60,"output_tokens":170,"#,
            r#""cached_input_tokens":null,"cache_write_tokens":null,"reasoning_tokens":null},"#,
            r#""turns":[{"turn":0,"query":"fix the bug","response_text":"done","#,
            r#""tool_calls":[{"tool_call_id":"call_a","tool":"bash","ok":true,"duration_ms":12}],"#,
            r#""duration_ms":2100,"input_tokens":60,"output_tokens":170}]}"#
        );
        let parsed: crate::memory::trajectory::TrajectoryRecord =
            serde_json::from_str(legacy).expect("a pre-events ledger line still parses");
        assert_eq!(
            parsed.outcome,
            crate::memory::trajectory::TrajectoryOutcome::Partial,
            "the legacy outcome label must survive the round trip"
        );

        let dir = temp_dir("backward-compatible");
        let run_observer = TrajectoryObserver::writing_to(dir.clone());
        run_observer.on_run_start(&RunStartContext {
            session_id: uuid::Uuid::new_v4(),
        });
        run_observer.on_run_end(&RunEndContext::new(true, None, 0, 4));
        run_observer.flush();
        let records = run_observer.records();
        let expected = format!(
            "{}\n",
            serde_json::to_string(&records[0]).expect("the record serializes")
        );
        let written =
            std::fs::read_to_string(dir.join("trajectory.jsonl")).expect("the ledger exists");
        assert_eq!(
            written, expected,
            "the per-run ledger's bytes must be exactly one serialized record"
        );
        assert!(
            !dir.join(EVENTS_FILE).exists(),
            "the per-run observer must not write the event stream's file"
        );
    }

    #[test]
    fn events_outside_a_run_are_ignored() {
        let observer = EventLedgerObserver::writing_to(temp_dir("outside-run"));

        observer.on_turn_start(&TurnStartContext {
            turn: 0,
            query: "no run yet".to_string(),
        });
        observer.on_fallback(&FallbackContext {
            from: "primary".to_string(),
            to: "backup".to_string(),
        });
        observer.on_run_end(&RunEndContext::new(true, None, 0, 0));
        observer.flush();
        assert!(
            !observer.sink.dir().join(EVENTS_FILE).exists(),
            "callbacks before any run start must write nothing"
        );

        observer.on_run_start(&RunStartContext {
            session_id: uuid::Uuid::new_v4(),
        });
        observer.on_run_end(&RunEndContext::new(true, None, 0, 0));
        let events = read_events(&observer);
        assert_eq!(
            events.len(),
            2,
            "the same observer must record normally once a run starts — the earlier absence was \
             the ignore path, not a broken sink"
        );
    }

    #[test]
    fn callbacks_after_a_run_end_are_ignored() {
        let observer = EventLedgerObserver::writing_to(temp_dir("after-run-end"));

        observer.on_run_start(&RunStartContext {
            session_id: uuid::Uuid::new_v4(),
        });
        observer.on_run_end(&RunEndContext::new(true, None, 0, 2));
        observer.on_turn_start(&TurnStartContext {
            turn: 0,
            query: "stray callback".to_string(),
        });
        observer.on_run_end(&RunEndContext::new(false, None, 0, 0));

        let events = read_events(&observer);
        assert_eq!(
            events.len(),
            2,
            "a stray callback after the run's end must write nothing — the closed run's stream \
             is sealed, matching the documented contract"
        );

        observer.on_run_start(&RunStartContext {
            session_id: uuid::Uuid::new_v4(),
        });
        observer.on_run_end(&RunEndContext::new(true, None, 0, 1));
        let reopened = read_events(&observer);
        assert_eq!(
            reopened.len(),
            4,
            "the next run must record normally — the earlier absence was the sealed-run gate, \
             not a broken sink"
        );
    }

    #[test]
    fn a_configured_capture_limit_bounds_the_events_ledger_query() {
        let observer =
            EventLedgerObserver::writing_to(temp_dir("capture-limit")).with_capture_limit(10);
        observer.on_run_start(&RunStartContext {
            session_id: uuid::Uuid::new_v4(),
        });
        observer.on_turn_start(&TurnStartContext {
            turn: 0,
            query: "a query far past ten characters".to_string(),
        });

        let events = read_events(&observer);
        assert_eq!(events.len(), 2, "one run start and one turn start");
        assert_eq!(
            events[1].data,
            serde_json::json!({"query": "a query fa"}),
            "the query must truncate at the observer's configured capture limit — ten \
             characters here"
        );
    }

    #[test]
    fn gate_decisions_land_in_the_ledger() {
        let observer = EventLedgerObserver::writing_to(temp_dir("gate-decision"));
        observer.on_run_start(&RunStartContext {
            session_id: uuid::Uuid::new_v4(),
        });
        observer.on_gate_decision(&GateDecisionContext {
            turn: 2,
            call_id: "call_gate".to_string(),
            decision: crate::tool::permission::GateDecision::new(
                "deploy",
                crate::tool::permission::GateVerdict::AskDenied,
                "ask",
                crate::tool::permission::GateRuleSource::AskResolver,
            )
            .for_args(&serde_json::json!({"target": "/etc"}))
            .with_reason("denied by user")
            .with_ts(1_700_000_000_000),
        });
        observer.on_run_end(&RunEndContext::new(true, None, 1, 5));

        let lines: Vec<TrajectoryEvent> = read_events(&observer);
        assert_eq!(lines.len(), 3, "run start, the decision, run end");
        let decision = lines.get(1).cloned().expect("the decision line exists");
        assert_eq!(
            decision.kind,
            TrajectoryEventKind::GateDecision,
            "the gate.decision label parses as the real kind, not the fallback"
        );
        assert_eq!(
            decision.turn,
            Some(2),
            "the line carries the dispatch's turn"
        );
        let data = decision.data;
        assert_eq!(data.get("call_id"), Some(&serde_json::json!("call_gate")));
        assert_eq!(data.get("verdict"), Some(&serde_json::json!("ask_denied")));
        assert_eq!(data.get("rule_id"), Some(&serde_json::json!("ask")));
        assert_eq!(
            data.get("rule_source"),
            Some(&serde_json::json!("ask_resolver"))
        );
        assert_eq!(
            data.get("args_digest"),
            Some(&serde_json::json!(
                crate::tool::permission::GateDecision::args_digest(
                    &serde_json::json!({"target": "/etc"})
                )
            )),
            "the digest rides the line — self-calibrated against the same public machinery"
        );
        assert_eq!(
            data.get("ts"),
            Some(&serde_json::json!(1_700_000_000_000_u64)),
        );
    }

    #[test]
    fn an_unknown_future_kind_still_parses_with_its_envelope_intact() {
        // `gate.decision` mapped in this version; `usage` is the label
        // still reserved and unemitted, so it exercises the fallback.
        let line = concat!(
            r#"{"seq":3,"ts":"2026-09-28T00:00:00Z","run_id":1,"session_id":"s-1","#,
            r#""turn":null,"kind":"usage","data":{"rule":"budget"}}"#
        );
        let event: TrajectoryEvent = serde_json::from_str(line).expect(
            "an unknown kind from a newer release must not reject the whole line — the \
             envelope and data survive for an older reader",
        );
        assert_eq!(
            event.kind,
            TrajectoryEventKind::Unknown,
            "the unrecognized kind label must land in the fallback variant"
        );
        assert_eq!(event.seq, 3, "the envelope's other fields must survive");
        assert_eq!(
            event.data,
            serde_json::json!({"rule": "budget"}),
            "the kind's payload must survive for a reader that does know the kind"
        );
    }

    #[test]
    fn the_observer_never_emits_the_unknown_kind() {
        let observer = EventLedgerObserver::writing_to(temp_dir("never-unknown"));
        let telemetry = compaction_telemetry();

        observer.on_run_start(&RunStartContext {
            session_id: uuid::Uuid::new_v4(),
        });
        observer.on_turn_start(&TurnStartContext {
            turn: 0,
            query: "fix the bug".to_string(),
        });
        observer.on_tool_pre(&ToolPreContext {
            prior_run: false,
            turn: 0,
            tool: "echo".to_string(),
            tool_call_id: "call_a".to_string(),
        });
        observer.on_gate_decision(&GateDecisionContext {
            turn: 0,
            call_id: "call_a".to_string(),
            decision: crate::tool::permission::GateDecision::new(
                "echo",
                crate::tool::permission::GateVerdict::Allow,
                "middleware",
                crate::tool::permission::GateRuleSource::Middleware,
            ),
        });
        observer.on_tool_post(&ToolPostContext {
            prior_run: false,
            tool_call_id: "call_a".to_string(),
            turn: 0,
            tool: "echo".to_string(),
            result_hash: None,
            is_error: false,
            duration: std::time::Duration::from_millis(1),
            display_hint: None,
        });
        observer.on_compaction(&CompactedContext {
            tokens_before: 10,
            tokens_after: 5,
            tokens_saved: 5,
            reason: crate::compact::CompactReason::ThresholdExceeded,
            evicted_messages: 0,
            telemetry,
            stage: None,
        });
        observer.on_fallback(&FallbackContext {
            from: "primary".to_string(),
            to: "backup".to_string(),
        });
        observer.on_model_switched(&ModelSwitchedContext {
            from: "primary".to_string(),
            to: "backup".to_string(),
        });
        observer.on_loop_detected(&LoopDetectedContext {
            pattern: "echo".to_string(),
            repetitions: 2,
        });
        observer.on_convergence_detected(&ConvergenceDetectedContext {
            action: "stop".to_string(),
        });
        observer.on_turn_end(&TurnEndContext {
            paused: false,
            prior_run: false,
            turn: 0,
            success: true,
            error: None,
            duration_ms: 1,
            input_tokens: 1,
            output_tokens: 1,
            cached_input_tokens: 0,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
            stop_reason: crate::stream::StreamStopReason::EndTurn,
            context_tokens: 10,
            context_window: None,
            history: std::sync::Arc::new(Vec::new()),
        });
        observer.on_run_end(&RunEndContext::new(true, None, 1, 1));

        let events = read_events(&observer);
        assert_eq!(events.len(), 12, "every mapped kind must have fired");
        assert!(
            events
                .iter()
                .all(|e| e.kind != TrajectoryEventKind::Unknown),
            "the fallback variant is deserialization-only — no callback may produce it"
        );
    }

    #[test]
    fn a_run_start_before_the_previous_run_ends_warns_and_restamps() {
        struct WarnCapture {
            messages: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        }
        impl WarnCapture {
            fn messages_containing(
                messages: &std::sync::Mutex<Vec<String>>,
                needle: &str,
            ) -> usize {
                messages
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|m| m.contains(needle))
                    .count()
            }
        }
        impl tracing::Subscriber for WarnCapture {
            fn enabled(&self, _meta: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::Id {
                tracing::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _from: &tracing::Id, _to: &tracing::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                struct MessageVisitor {
                    message: String,
                }
                impl tracing::field::Visit for MessageVisitor {
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        if field.name() == "message" {
                            self.message = format!("{value:?}");
                        }
                    }
                }
                let mut visitor = MessageVisitor {
                    message: String::new(),
                };
                event.record(&mut visitor);
                self.messages.lock().unwrap().push(visitor.message);
            }
            fn enter(&self, _id: &tracing::Id) {}
            fn exit(&self, _id: &tracing::Id) {}
        }

        let observer = EventLedgerObserver::writing_to(temp_dir("restamp"));
        let messages = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let capture = WarnCapture {
            messages: std::sync::Arc::clone(&messages),
        };
        tracing::subscriber::with_default(capture, || {
            observer.on_run_start(&RunStartContext {
                session_id: uuid::Uuid::new_v4(),
            });
            observer.on_turn_start(&TurnStartContext {
                turn: 0,
                query: "first run".to_string(),
            });
            observer.on_run_start(&RunStartContext {
                session_id: uuid::Uuid::new_v4(),
            });
            observer.on_turn_end(&TurnEndContext {
                paused: false,
                prior_run: false,
                turn: 0,
                success: true,
                error: None,
                duration_ms: 5,
                input_tokens: 1,
                output_tokens: 1,
                cached_input_tokens: 0,
                cache_write_tokens: 0,
                reasoning_tokens: 0,
                stop_reason: crate::stream::StreamStopReason::EndTurn,
                context_tokens: 10,
                context_window: None,
                history: std::sync::Arc::new(Vec::new()),
            });
            observer.on_run_end(&RunEndContext::new(true, None, 1, 5));
        });
        assert_eq!(
            WarnCapture::messages_containing(&messages, "before the previous run ended"),
            1,
            "exactly one warn must name the broken one-active-run contract"
        );

        let events = read_events(&observer);
        let stamped: Vec<(u64, u64, &str)> = events
            .iter()
            .map(|e| (e.run_id, e.seq, e.kind.label()))
            .collect();
        assert_eq!(
            stamped,
            vec![
                (1, 1, "run.started"),
                (1, 2, "turn.started"),
                (2, 1, "run.started"),
                (2, 2, "turn.ended"),
                (2, 3, "run.ended"),
            ],
            "the mid-flight restart must step the run id and restart the sequence, keeping every \
             already-written line"
        );
    }

    #[test]
    fn separate_ledger_files_do_not_share_lines() {
        let dir = temp_dir("disjoint");
        let run_observer = TrajectoryObserver::writing_to(dir.clone());
        let event_observer = EventLedgerObserver::writing_to(dir.clone());

        let session_id = uuid::Uuid::new_v4();
        run_observer.on_run_start(&RunStartContext { session_id });
        run_observer.on_run_end(&RunEndContext::new(true, None, 0, 3));
        event_observer.on_run_start(&RunStartContext { session_id });
        event_observer.on_run_end(&RunEndContext::new(true, None, 0, 3));
        run_observer.flush();
        event_observer.flush();

        let run_ledger = std::fs::read_to_string(dir.join("trajectory.jsonl"))
            .expect("the per-run ledger exists");
        let event_ledger =
            std::fs::read_to_string(dir.join(EVENTS_FILE)).expect("the events ledger exists");
        let run_lines: Vec<&str> = run_ledger.lines().filter(|line| !line.is_empty()).collect();
        let event_lines: Vec<&str> = event_ledger
            .lines()
            .filter(|line| !line.is_empty())
            .collect();
        assert_eq!(run_lines.len(), 1, "one run, one per-run record");
        assert_eq!(event_lines.len(), 2, "one run, two mapped events");
        assert!(
            serde_json::from_str::<crate::memory::trajectory::TrajectoryRecord>(event_lines[0])
                .is_err(),
            "an event line must not parse as a per-run record"
        );
        assert!(
            serde_json::from_str::<TrajectoryEvent>(run_lines[0]).is_err(),
            "a per-run record must not parse as an event line"
        );
    }

    /// One turn-end context carrying the given usage classes.
    ///
    /// The fields the cost stamp reads, with the rest at inert values;
    /// in-crate construction is the test tree's right even where the
    /// context is `#[non_exhaustive]` to hosts.
    fn turn_end_usage(
        turn: usize,
        input: u64,
        output: u64,
        cached_input: u64,
        cache_write: u64,
    ) -> TurnEndContext {
        TurnEndContext {
            paused: false,
            prior_run: false,
            turn,
            success: true,
            error: None,
            duration_ms: 5,
            input_tokens: input,
            output_tokens: output,
            cached_input_tokens: cached_input,
            cache_write_tokens: cache_write,
            reasoning_tokens: 0,
            stop_reason: crate::stream::StreamStopReason::EndTurn,
            context_tokens: input.saturating_add(output),
            context_window: None,
            history: std::sync::Arc::new(Vec::new()),
        }
    }

    /// A priced test table, dated to order.
    ///
    /// `2999-01-01` keeps every stamp fresh and `2000-01-01` keeps
    /// every stamp stale, on any day the test runs — the wall clock
    /// never decides these asserts.
    fn stamp_table(pricing_updated: &str) -> std::sync::Arc<crate::pricing::PriceTable> {
        let json = format!(
            r#"{{ "table_version": "stamp-table", "pricing_updated": "{pricing_updated}",
                "models": {{ "gpt-4o": {{ "input_per_mtok": 2.5, "output_per_mtok": 10.0,
                                          "cache_read_per_mtok": 1.25 }} }} }}"#
        );
        std::sync::Arc::new(
            crate::pricing::PriceTable::from_json(&json).expect("valid stamp table"),
        )
    }

    /// Drive one priced turn through an observer: run, turn, stream
    /// success naming the served model, turn end carrying the usage.
    fn drive_priced_turn(observer: &EventLedgerObserver, model: &str) {
        observer.on_run_start(&RunStartContext {
            session_id: uuid::Uuid::new_v4(),
        });
        observer.on_turn_start(&TurnStartContext {
            turn: 0,
            query: "price me".to_string(),
        });
        observer.on_stream_success(&StreamContext::new(0, model.to_string(), 50, 25));
        observer.on_turn_end(&turn_end_usage(0, 50, 25, 10, 5));
        observer.on_run_end(&RunEndContext::new(true, None, 1, 5));
    }

    /// The one `turn.ended` line of a driven observer, as a JSON value.
    fn turn_ended_payload(observer: &EventLedgerObserver) -> Value {
        let events = read_events(observer);
        events
            .iter()
            .find(|event| event.kind == TrajectoryEventKind::TurnEnded)
            .map(|event| event.data.clone())
            .expect("the driven run wrote exactly one turn.ended line")
    }

    #[test]
    fn cost_stamped_at_capture_with_table_version() {
        let dir = temp_dir("cost-stamped");
        let observer =
            EventLedgerObserver::writing_to(&dir).with_price_table(stamp_table("2999-01-01"));
        drive_priced_turn(&observer, "gpt-4o-2024-08-06");
        let data = turn_ended_payload(&observer);
        let cost = data
            .get("cost")
            .expect("a table-carrying ledger stamps the turn's cost")
            .as_object()
            .expect("a priced stamp is an object");
        assert_eq!(
            cost.get("model").and_then(Value::as_str),
            Some("gpt-4o"),
            "the dated id prices under its family key"
        );
        assert_eq!(
            cost.get("table_version").and_then(Value::as_str),
            Some("stamp-table"),
            "the stamp carries the table version it was computed under"
        );
        assert_eq!(
            cost.get("pricing_updated").and_then(Value::as_str),
            Some("2999-01-01")
        );
        assert_eq!(
            cost.get("stale").and_then(Value::as_bool),
            Some(false),
            "a future-dated table stamps fresh on any day the test runs"
        );
        assert_eq!(
            cost.get("input_usd_micro").and_then(Value::as_u64),
            Some(87)
        );
        assert_eq!(
            cost.get("cache_read_usd_micro").and_then(Value::as_u64),
            Some(12)
        );
        assert_eq!(
            cost.get("cache_write_usd_micro").and_then(Value::as_u64),
            Some(12)
        );
        assert_eq!(
            cost.get("output_usd_micro").and_then(Value::as_u64),
            Some(250)
        );
        assert_eq!(
            cost.get("total_usd_micro").and_then(Value::as_u64),
            Some(361)
        );
        assert!(
            data.get("cost_note").is_none(),
            "a priced stamp carries no note"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unknown_model_costs_null_with_warning_not_a_guess() {
        let dir = temp_dir("cost-null");
        let observer =
            EventLedgerObserver::writing_to(&dir).with_price_table(stamp_table("2999-01-01"));
        drive_priced_turn(&observer, "my-fine-tune-9000");
        let data = turn_ended_payload(&observer);
        assert!(
            data.get("cost").is_some_and(Value::is_null),
            "an unpriced model stamps cost null, never a number: {:?}",
            data.get("cost")
        );
        assert_eq!(
            data.get("cost_note").and_then(Value::as_str),
            Some("unpriced model: my-fine-tune-9000"),
            "the note names the model the table does not price"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn stale_table_flags_its_stamps() {
        let dir = temp_dir("cost-stale");
        let observer =
            EventLedgerObserver::writing_to(&dir).with_price_table(stamp_table("2000-01-01"));
        drive_priced_turn(&observer, "gpt-4o");
        let data = turn_ended_payload(&observer);
        assert_eq!(
            data.get("cost")
                .and_then(|cost| cost.get("stale"))
                .and_then(Value::as_bool),
            Some(true),
            "a table decades past its pricing date flags every stamp it writes"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_table_less_ledger_writes_no_cost_field_at_all() {
        let dir = temp_dir("cost-absent");
        let observer = EventLedgerObserver::writing_to(&dir);
        drive_priced_turn(&observer, "gpt-4o");
        let data = turn_ended_payload(&observer);
        assert!(
            data.get("cost").is_none() && data.get("cost_note").is_none(),
            "without a table the line carries exactly the fields it always did"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_turn_without_a_served_model_says_so_instead_of_guessing() {
        let dir = temp_dir("cost-nomodel");
        let observer =
            EventLedgerObserver::writing_to(&dir).with_price_table(stamp_table("2999-01-01"));
        observer.on_run_start(&RunStartContext {
            session_id: uuid::Uuid::new_v4(),
        });
        observer.on_turn_start(&TurnStartContext {
            turn: 0,
            query: "a turn that never saw a successful stream".to_string(),
        });
        observer.on_turn_end(&turn_end_usage(0, 50, 25, 0, 0));
        observer.on_run_end(&RunEndContext::new(false, None, 0, 5));
        let data = turn_ended_payload(&observer);
        assert!(
            data.get("cost").is_some_and(Value::is_null),
            "a turn with no recorded model stamps null, never a guess"
        );
        assert_eq!(
            data.get("cost_note").and_then(Value::as_str),
            Some("no served model recorded for this turn")
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_failed_turn_after_a_served_one_costs_null_not_the_previous_model() {
        let dir = temp_dir("cost-stale-model");
        let observer =
            EventLedgerObserver::writing_to(&dir).with_price_table(stamp_table("2999-01-01"));
        observer.on_run_start(&RunStartContext {
            session_id: uuid::Uuid::new_v4(),
        });
        observer.on_turn_start(&TurnStartContext {
            turn: 0,
            query: "served fine".to_string(),
        });
        observer.on_stream_success(&StreamContext::new(0, "gpt-6.1-sol".to_string(), 50, 25));
        observer.on_turn_end(&turn_end_usage(0, 50, 25, 0, 0));
        observer.on_turn_start(&TurnStartContext {
            turn: 1,
            query: "this model call dies".to_string(),
        });
        observer.on_turn_end(&turn_end_usage(1, 30, 0, 0, 0));
        observer.on_run_end(&RunEndContext::new(false, None, 1, 5));

        let events = read_events(&observer);
        let failed_turn = events
            .iter()
            .find(|event| event.kind == TrajectoryEventKind::TurnEnded && event.turn == Some(1))
            .expect("the failed turn still writes its turn.ended line");
        assert!(
            failed_turn.data.get("cost").is_some_and(Value::is_null),
            "a failed model call prices nothing — never under the previous \
             turn's model: {:?}",
            failed_turn.data.get("cost")
        );
        assert_eq!(
            failed_turn.data.get("cost_note").and_then(Value::as_str),
            Some("no served model recorded for this turn")
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_paused_run_end_and_a_restored_turn_end_are_told_apart_in_the_payloads() {
        use crate::observer::{RunEndContext, TurnEndContext};
        use crate::stream::StreamStopReason;
        use std::sync::Arc;

        let paused = RunEndContext {
            paused_at: Some(1),
            ..RunEndContext::new(true, None, 1, 5)
        };
        assert_eq!(
            run_ended_data(&paused)["paused_at"],
            serde_json::json!(1),
            "a paused end names the turn it stopped after"
        );
        let ordinary = RunEndContext::new(true, None, 1, 5);
        assert_eq!(
            run_ended_data(&ordinary)["paused_at"],
            serde_json::json!(null),
            "an ordinary end does not"
        );

        let restored = TurnEndContext {
            paused: true,
            prior_run: true,
            turn: 0,
            success: true,
            error: None,
            duration_ms: 1,
            input_tokens: 5,
            output_tokens: 5,
            stop_reason: StreamStopReason::ToolCall,
            context_tokens: 0,
            context_window: None,
            history: Arc::new(Vec::new()),
            cached_input_tokens: 0,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
        };
        assert_eq!(
            turn_ended_data(&restored)["prior_run"],
            serde_json::json!(true),
            "the restored completion is flagged in the stream"
        );
        assert_eq!(
            turn_ended_data(&restored)["paused"],
            serde_json::json!(true),
            "and a turn a pause cut short is flagged in the stream beside its success and error"
        );
    }
}
