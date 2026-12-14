//! Engine span hierarchy: `agent.run` / `agent.turn` / `agent.tool`.
//!
//! The three headline nesting points of a [`BareLoop`](crate::engine::BareLoop)
//! run emit DEBUG spans on target `loopctl::engine`, so one run renders as a
//! readable trace tree in any `tracing-subscriber`-backed collector — and,
//! through an `OTLP` exporter, in Jaeger/Tempo/Grafana. Wire-facing
//! fields carry their **final** `OTel GenAI` names from emission
//! (`gen_ai.request.model`, `gen_ai.usage.*`, `error.type`, …): an exporter
//! maps span fields one-to-one and renames nothing.
//!
//! The tree, per run:
//!
//!```text
//! agent.run            gen_ai.operation.name=invoke_agent  gen_ai.conversation.id=…  gen_ai.request.model=…
//! ├─ agent.turn        turn=0  query="…"  → records outcome, duration_ms, usage on close
//! ├─ agent.tool        gen_ai.tool.name=…  gen_ai.tool.call.id=…  → records outcome, duration_ms, error.type
//! └─ …
//!```
//!
//! Tool spans describe one dispatch each; when the engine runs the tool
//! phase from its state-machine driver (a turn's tool calls dispatch after
//! the model call returned), a tool span parents to the enclosing run scope
//! rather than the finished turn — structure the handlers dictate, not a
//! lost parent. The pre-existing subsystem spans ([`structured`](crate::structured)'s
//! `structured.extract`, [`trajectory`](crate::memory::trajectory)'s
//! `trajectory.run`, `memory.extract`) are untouched children wherever they
//! nest.
//!
//! # Spans are entered only around `await` via
//! [`Instrument`](tracing::Instrument)
//!
//! Like [`structured.extract`](crate::structured), every span here attaches
//! to its region's future through [`tracing::Instrument`] — never an
//! `EnterGuard` held across an `await`, which
//! a work-stealing runtime could migrate between threads. Recording happens
//! on the span handle while the handle is alive, so a collector sees the
//! recorded `outcome` before the span closes.
//!
//! # Level and target guide (the `RUST_LOG` contract)
//!
//! | Target | Emissions | Levels |
//! |---|---|---|
//! | `loopctl::engine` | the span tree + signal events | spans/events DEBUG; lifecycle progression INFO; problems WARN (bounded per contract — once per condition) |
//! | `loopctl::metrics` | metric events | DEBUG only; never spans. The [`MetricsLayer`](crate::metrics::MetricsLayer) host filter needs `loopctl::metrics=debug` |
//! | `loopctl::compact`, `::structured`, `::trajectory`, `::memory`, `::pricing`, `::provider::forensics` | existing events plus `structured.extract` / `trajectory.run` spans | DEBUG; forensics WARN bounded |
//! | spans in general | all loopctl spans | DEBUG — always on; an `INFO` filter keeps an events-only log |
//!
//! Presets: `loopctl=warn` production · `loopctl=info` lifecycle events ·
//! `loopctl=debug` full trace trees, signal events, plus metric events.
//!
//! # Signal events (the engine's transparency layer)
//!
//! Beyond the span tree, the engine narrates its decisions as named
//! DEBUG events on target `loopctl::engine` — one per decision point,
//! each with a fixed field set. Under an `OTLP` exporter they attach as
//! events on the span in whose scope they fire (a compaction under its
//! run, a steering drain under the turn it steers), so one trace reads
//! as the whole story. The vocabulary is closed — every name below is
//! pinned: the names ride [`SIGNAL_EVENT_NAMES`], which the vocabulary
//! pin iterates, and a new signal is added to this table first:
//!
//! | Event | Fires at | Fields |
//! |---|---|---|
//! | `loopctl.compaction` | a compaction pass settles | `reason` (`prune`/`threshold`/`emergency`/`manual`), `tokens_before`, `tokens_after`, `outcome` (`applied`/`noop`/`deferred`/`failed`) |
//! | `loopctl.steering_drain` | accepted guidance joins the next turn | `count` |
//! | `loopctl.model_switch` | the active model changes | `from`, `to` |
//! | `loopctl.transport_fallback` | a failed stream is recovered on the non-streaming transport | `turn` |
//! | `loopctl.salvage` | a salvage retry is armed toward shrinking | `kind` (`overflow`/`length_cut`), `turn`, `target_tokens` |
//! | `loopctl.cancelled` | the run ends by cancellation | `turn` |
//! | `loopctl.hook_followup` | a hook extends a clean run by one turn | `origin` (hook-declared id, never prompt content) |
//!
//! None of them carry message content — names, counts, token figures,
//! and model ids only — so turning this layer on is not turning content
//! capture on: beyond `query`, content rides a span only under the host
//! switches of [the next section](#content-on-the-spans). Figures are honest
//! counts on one scale — the engine's provider-token figure, never the
//! compaction manager's raw counts: a pass where no compaction ran
//! reports the conversation unchanged (`after == before`), a failed
//! pass that measured reports its figures (the conversation's measured
//! size, and — when the pass produced a result the window refused —
//! that result's own size), zeros only when nothing was ever measured,
//! and an outcome is settled by the machine's own decision — `applied`
//! only when it adopts the compacted history, `noop` only when it
//! accepts the unchanged feed; a result that shrank nothing is refused
//! by the no-progress guard and narrates as `failed`. A salvage reports
//! the target the retry aims at — the compaction may still decline,
//! which the run's settlement narrates.
//!
//! The `query` field rides the turn span, which is DEBUG — a host filtering
//! at DEBUG opts into user-content capture, mirroring `OTel`'s content-capture
//! convention — unless the host turns the prompt off first through
//! [`set_prompt_capture`], which keeps the tree at DEBUG and leaves the text
//! out. Provider body capture remains [`forensics`](crate::provider)'s
//! explicit, separately-targeted feature.
//!
//! # Content on the spans
//!
//! `query` aside, a span carries content only under a host switch, and both
//! switches are off by default — a host filtering at `DEBUG` for the tree
//! exports exactly the metadata it always did. With
//! [`set_turn_content_capture`] on, a turn span carries the turn's input as
//! [`fields::INPUT_VALUE`] and its reply as [`fields::OUTPUT_VALUE`], and
//! every span the run opens for its first turn also the system
//! instructions as [`fields::SYSTEM_INSTRUCTIONS`]; with
//! [`set_tool_content_capture`] on, a
//! tool span carries the call's arguments and result under the same two
//! keys. These are the names a collector fills an observation's input and
//! output from, which `query` cannot give it. Every content field passes
//! the host's [redaction pass](set_content_redactor) when one is set, and
//! is cut at [`content_max_bytes`].

use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tracing::Level;

use crate::observer::{ToolPreContext, TurnStartContext};

/// Span field names — the emitter↔exporter contract.
///
/// An `OTLP` exporter maps span fields one-to-one onto `OTLP` attributes
/// and renames nothing, so these constants are the durable wire names:
/// engine instrumentation writes them, exporters read them, and a test
/// pins every spelling. Field values are strings unless noted;
/// `Empty`-initialized fields record only when the outcome is known.
pub mod fields {
    /// `OTel GenAI` operation name.
    ///
    /// Values: `"invoke_agent"` on `agent.run`, `"execute_tool"` on
    /// `agent.tool`. The discriminator `OTel GenAI` consumers switch on to
    /// decide which attribute set a span claims to carry.
    pub const OPERATION: &str = "gen_ai.operation.name";

    /// Run/session id as the `OTel GenAI` conversation id.
    ///
    /// The [`RunStartContext`](crate::observer::RunStartContext) uuid,
    /// rendered with `display`, shared by every span of one run so a
    /// collector can group runs across processes.
    pub const CONVERSATION_ID: &str = "gen_ai.conversation.id";

    /// Model requested for this operation, on both spans that carry it.
    ///
    /// On the run span this is the run's starting model — the client's
    /// configured name at `run()` entry; routing fallbacks are their
    /// own events, so the run-level field stays the *requested* name a
    /// host configures. On the turn span it is the model serving that
    /// turn (see [`record_turn_model`](super::record_turn_model)),
    /// which a fallback chain or a mid-run switch can change after the
    /// run opens.
    pub const REQUEST_MODEL: &str = "gen_ai.request.model";

    /// Turn index within the run (loopctl-neutral extra).
    ///
    /// Zero-based, matching [`TurnStartContext`](crate::observer::TurnStartContext::turn);
    /// `OTel GenAI` has no equivalent attribute, so the neutral name keeps
    /// it out of the standard namespace.
    pub const TURN: &str = "turn";

    /// Turn input text — DEBUG-only, host-filterable, and behind the
    /// prompt-capture switch.
    ///
    /// Rides the DEBUG turn span, recorded when the turn is assembled
    /// — steering injections included, the same string the turn-start
    /// observers receive — so a host filtering at DEBUG opts into
    /// user-content capture unless it turns the prompt off through
    /// [`set_prompt_capture`](super::set_prompt_capture) before its first
    /// run; at INFO and above the span (and the text) never materializes.
    pub const QUERY: &str = "query";

    /// An operation's input — a turn's assembled input, a tool call's
    /// arguments — behind the content switches.
    ///
    /// The key a collector reads an observation's input from. On the turn
    /// span it carries the same string [`QUERY`] does; on the tool span, the
    /// call's arguments as the model wrote them. It leaves only under
    /// [`set_turn_content_capture`](super::set_turn_content_capture) or
    /// [`set_tool_content_capture`](super::set_tool_content_capture).
    pub const INPUT_VALUE: &str = "input.value";

    /// An operation's output — a turn's reply, a tool call's result —
    /// behind the content switches.
    ///
    /// The key a collector reads an observation's output from. On the turn
    /// span it is the model's visible reply, empty when the response held
    /// only tool calls; on the tool span, the result the model will see. It
    /// leaves under the same two switches as [`INPUT_VALUE`].
    pub const OUTPUT_VALUE: &str = "output.value";

    /// The run's system instructions, on its first-turn spans alone.
    ///
    /// The `OTel GenAI` key for the system prompt. Recorded on every span
    /// the run opens for its first turn — a first turn deferred to
    /// compaction or retried by the overflow salvage opens more than one —
    /// and on no later turn's, where a reader looks for it, and only under
    /// [`set_turn_content_capture`](super::set_turn_content_capture).
    pub const SYSTEM_INSTRUCTIONS: &str = "gen_ai.system_instructions";

    /// Tool name as `OTel GenAI` spells it for `execute_tool` spans.
    ///
    /// The registry name the model called, pre-correction: what the
    /// model asked for, which is what a trace reader correlates with
    /// the assistant message.
    pub const TOOL_NAME: &str = "gen_ai.tool.name";

    /// Provider-assigned tool-call id.
    ///
    /// The same string the metric emission carries, letting a consumer
    /// join a trace span to its counter sample and to the conversation
    /// history entry.
    pub const TOOL_CALL_ID: &str = "gen_ai.tool.call.id";

    /// `OTel GenAI` input-token usage, recorded at the turn's end.
    ///
    /// The provider-reported figure from [`TurnEndContext`](crate::observer::TurnEndContext::input_tokens),
    /// not the engine's local estimate — usage fields mean billing
    /// numbers here.
    pub const USAGE_INPUT_TOKENS: &str = "gen_ai.usage.input_tokens";

    /// `OTel GenAI` output-token usage, recorded at the turn's end.
    ///
    /// Provider-reported, paired with the input figure; recorded on
    /// every settled turn, zero where the provider reported no usage
    /// (a turn that failed before any report never reaches the
    /// record).
    pub const USAGE_OUTPUT_TOKENS: &str = "gen_ai.usage.output_tokens";

    /// `OTel GenAI` cached-read usage (the provider usage-detail fields' own names).
    ///
    /// Cache-read input tokens; recorded on turns whose provider
    /// reported cache detail, absent otherwise — absence distinguishes
    /// "provider said nothing" from "nothing was cached".
    pub const USAGE_CACHE_READ_INPUT_TOKENS: &str = "gen_ai.usage.cache_read.input_tokens";

    /// `OTel GenAI` cache-write usage, the cache-creation counterpart.
    ///
    /// Tokens written to the provider cache this turn; recorded under
    /// the same presence rule as [`USAGE_CACHE_READ_INPUT_TOKENS`].
    pub const USAGE_CACHE_WRITE_INPUT_TOKENS: &str = "gen_ai.usage.cache_creation.input_tokens";

    /// `OTel GenAI` reasoning-token count for the turn's response.
    ///
    /// The reasoning-token figure under its `GenAI` spelling; reasoning
    /// bills as output, and this separates the thinking part from the
    /// visible one.
    pub const RESPONSE_REASONING_TOKENS: &str = "gen_ai.response.reasoning_tokens";

    /// `OTel` error classification, recorded when the operation failed.
    ///
    /// A bounded class name from [`error_type`](super::error_type) (never the message
    /// text), matching `OTel`'s `error.type` semantics: a cardinality-
    /// limited reason code, safe as a metric label downstream.
    pub const ERROR_TYPE: &str = "error.type";

    /// Loopctl-neutral rollup key: `"ok"`, `"error"`, or `"paused"`.
    ///
    /// Recorded on every span that reaches an outcome, so dashboards
    /// group by result without parsing the `OTel` fields; a span without
    /// the field was interrupted before any outcome was knowable.
    /// `paused` is a turn's alone: the pause cut its model call short,
    /// which is the host's doing and not a failure of the turn.
    pub const OUTCOME: &str = "outcome";

    /// Wall-clock milliseconds, loopctl-neutral extra.
    ///
    /// Recorded post-settle beside [`OUTCOME`]; span duration measured
    /// by the collector remains the primary timing — this is the
    /// engine's own view, matching the metric events' unit.
    pub const DURATION_MS: &str = "duration_ms";
}

/// Span name for the whole run: one per [`run`](crate::engine::core::Loop::run)
/// call that reaches the engine.
pub const AGENT_RUN_SPAN: &str = "agent.run";

/// Span name for one turn: the model call and its immediate aftermath.
///
/// One per turn of a run, from the engine's model-call step until its
/// results are committed; the turn index and input text ride the span
/// itself.
pub const TURN_SPAN: &str = "agent.turn";

/// Span name for one settled tool dispatch.
///
/// One per dispatch attempt reaching a settled result — soft errors
/// included — mirroring the `loopctl.tools.calls` counter event so the
/// two signals describe the same fact.
pub const TOOL_SPAN: &str = "agent.tool";

/// The target every engine span carries.
///
/// One target for the hierarchy so `RUST_LOG` can raise or drop trace
/// spans without touching the metric events (`loopctl::metrics`) or
/// any subsystem's own emissions.
pub const TARGET: &str = "loopctl::engine";

/// Every signal-event name the engine emits, in dictionary order.
///
/// The single list the vocabulary pin iterates: the test fires each
/// helper and asserts its event carries one of these names, and
/// rejects an emission the list does not declare. The helpers spell
/// the names in their own emissions, so a helper that drifts from
/// this list fails the vocabulary pin.
pub const SIGNAL_EVENT_NAMES: [&str; 7] = [
    "loopctl.cancelled",
    "loopctl.compaction",
    "loopctl.hook_followup",
    "loopctl.model_switch",
    "loopctl.salvage",
    "loopctl.steering_drain",
    "loopctl.transport_fallback",
];

/// The settled outcome of one compaction pass, as the
/// `loopctl.compaction` event narrates it.
///
/// A closed vocabulary: the engine constructs these at its call
/// sites, so a misspelled outcome cannot reach the wire the way a
/// free-form string literal could. The spellings are the wire
/// contract an `OTLP` consumer groups on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompactionPassOutcome {
    /// Compacted history was adopted; the conversation shrank.
    ///
    /// The pass rewrote the history and the machine took the result;
    /// `tokens_after` is the adopted conversation's measured size.
    /// Emitted only after the machine accepted the result — a
    /// shrank-nothing compacted history the no-progress guard refuses
    /// narrates as [`Failed`](Self::Failed).
    Applied,

    /// The pass changed nothing and the conversation stands.
    ///
    /// No compactor ran, a hook vetoed the pass, or the manager
    /// reported no action; both figures are measurements of the same
    /// unchanged conversation. Emitted only when the machine accepted
    /// the unchanged feed — a no-progress stall the guard refuses
    /// narrates as [`Failed`](Self::Failed).
    Noop,

    /// A threshold pass could not shrink below the line; the turn
    /// serves uncompacted.
    ///
    /// The compactor errored while the payload still fit the window,
    /// or the pass could not shrink below the threshold; the next turn
    /// retries the same compactor.
    Deferred,

    /// The pass errored into the run.
    ///
    /// Either the compactor failed, its result still did not fit, or
    /// the machine's no-progress guard refused a pass that shrank
    /// nothing — compacted or unchanged alike; the run ends. A pass
    /// that measured reports its figures — the conversation's measured
    /// size, and the rejected result's own when one was produced.
    Failed,
}

impl CompactionPassOutcome {
    /// The wire spelling the `loopctl.compaction` event carries.
    ///
    /// One word per outcome, stable across releases — a consumer's
    /// dashboard groups on it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Applied => "applied",
            Self::Noop => "noop",
            Self::Deferred => "deferred",
            Self::Failed => "failed",
        }
    }
}

/// Which rejection a salvage retry answers, as the `loopctl.salvage`
/// event narrates it.
///
/// A closed vocabulary mirroring the engine's two salvage arms; the
/// engine constructs these at its call sites, so a misspelled kind
/// cannot reach the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SalvageKind {
    /// The provider reported the window: an oversized-prompt rejection.
    ///
    /// The provider's own error named the limit; the retry compacts
    /// toward a target strictly under the refused payload.
    Overflow,

    /// The response ended at the output limit with no visible text.
    ///
    /// The wire cannot report this case; the engine reads the shape
    /// and remedies it as an over-full context.
    LengthCut,
}

impl SalvageKind {
    /// The wire spelling the `loopctl.salvage` event carries.
    ///
    /// One word per arm, stable across releases — a consumer's
    /// dashboard groups on it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Overflow => "overflow",
            Self::LengthCut => "length_cut",
        }
    }
}

/// Creates the `agent.run` span for one engine run.
///
/// Built at the driver before its future starts polling, so the run's
/// first emission is already a child. Callers attach it with
/// [`Instrument`](tracing::Instrument) around the run future and record
/// [`fields::OUTCOME`] / [`fields::DURATION_MS`] / [`fields::ERROR_TYPE`]
/// on the settled tail; the conversation id is the session uuid every
/// [`RunStartContext`](crate::observer::RunStartContext) carries.
///
/// Field spellings here mirror the [`fields`] constants literally —
/// `tracing`'s macro syntax takes names, not paths — and the span
/// test suite pins every emission against the constants, so the two
/// can never drift silently.
///
/// Everything the engine records after construction is declared
/// [`Empty`](tracing::field::Empty) at construction: `Span::record`
/// resolves names against the constructed field set, so a field
/// that was never declared is silently dropped rather than added.
#[must_use = "the Span must be entered or recorded to take effect"]
pub fn agent_run_span(session_id: uuid::Uuid, model: &str) -> tracing::Span {
    tracing::span!(
        target: TARGET,
        Level::DEBUG,
        AGENT_RUN_SPAN,
        "gen_ai.operation.name" = "invoke_agent",
        "gen_ai.conversation.id" = %session_id,
        "gen_ai.request.model" = model,
        "outcome" = tracing::field::Empty,
        "duration_ms" = tracing::field::Empty,
        "error.type" = tracing::field::Empty,
    )
}

/// Creates the `agent.turn` span for one model-call turn.
///
/// Carries the turn index, the conversation id — `session_id`, the same
/// [`fields::CONVERSATION_ID`] the run span records, so a backend groups
/// the turn under the conversation from the span's own attributes — and,
/// because the span is DEBUG, an explicit host opt-in for content capture,
/// the input text, which opens unset and arrives through
/// [`record_turn_query`] once the turn is assembled — as do the content
/// fields [`fields::INPUT_VALUE`], [`fields::OUTPUT_VALUE`] and
/// [`fields::SYSTEM_INSTRUCTIONS`], which arrive through
/// [`record_turn_input`], [`record_turn_output`] and
/// [`record_system_instructions`] under the turn content switch alone.
/// Each opens unset rather than empty for the same reason every other
/// late-filled field here does: a recorded `tracing` field is *added* to
/// the `OTel` attribute list, not swapped in, so an opening value ships
/// alongside the recorded one and the backend receives the key twice.
/// The engine records [`fields::OUTCOME`], duration, the usage fields,
/// and — once the request is assembled — the serving model (a fallback
/// chain can change it mid-run, so the run span's model is only the
/// starting one) at the turn's boundaries before the handle closes.
#[must_use = "the Span must be entered or recorded to take effect"]
pub fn turn_span(ctx: &TurnStartContext, session_id: uuid::Uuid) -> tracing::Span {
    tracing::span!(
        target: TARGET,
        Level::DEBUG,
        TURN_SPAN,
        "turn" = ctx.turn,
        "gen_ai.conversation.id" = %session_id,
        "query" = tracing::field::Empty,
        "input.value" = tracing::field::Empty,
        "output.value" = tracing::field::Empty,
        "gen_ai.system_instructions" = tracing::field::Empty,
        "gen_ai.request.model" = tracing::field::Empty,
        "outcome" = tracing::field::Empty,
        "duration_ms" = tracing::field::Empty,
        "gen_ai.usage.input_tokens" = tracing::field::Empty,
        "gen_ai.usage.output_tokens" = tracing::field::Empty,
        "gen_ai.usage.cache_read.input_tokens" = tracing::field::Empty,
        "gen_ai.usage.cache_creation.input_tokens" = tracing::field::Empty,
        "gen_ai.response.reasoning_tokens" = tracing::field::Empty,
    )
}

/// Creates the `agent.tool` span for one dispatch attempt.
///
/// Carries the `GenAI` `execute_tool` shape — name and provider-assigned
/// call id — the conversation id as `session_id` (see [`turn_span`]), and
/// [`fields::OUTCOME`], [`fields::DURATION_MS`], and [`fields::ERROR_TYPE`]
/// declared empty for the post-settle record. The call's arguments and
/// result open unset as [`fields::INPUT_VALUE`] and
/// [`fields::OUTPUT_VALUE`] and arrive through [`record_tool_input`] and
/// [`record_tool_output`] under the tool content switch alone.
#[must_use = "the Span must be entered or recorded to take effect"]
pub fn tool_span(ctx: &ToolPreContext, session_id: uuid::Uuid) -> tracing::Span {
    tracing::span!(
        target: TARGET,
        Level::DEBUG,
        TOOL_SPAN,
        "gen_ai.operation.name" = "execute_tool",
        "gen_ai.conversation.id" = %session_id,
        "gen_ai.tool.name" = ctx.tool.as_str(),
        "gen_ai.tool.call.id" = ctx.tool_call_id.as_str(),
        "input.value" = tracing::field::Empty,
        "output.value" = tracing::field::Empty,
        "outcome" = tracing::field::Empty,
        "duration_ms" = tracing::field::Empty,
        "error.type" = tracing::field::Empty,
    )
}

/// Whether the turn span carries the assembled prompt under `query`.
///
/// On by default, so the exported turn span is what it always was. A host
/// that filters `loopctl::engine` at `DEBUG` for the span tree and must not
/// send the prompt turns it off through [`set_prompt_capture`] before its
/// first run; the switch is process-wide, and a host that captures the
/// prompt for some sinks and not others sets it once for the strictest
/// policy it serves. Read back through [`prompt_capture`].
static PROMPT_CAPTURE: AtomicBool = AtomicBool::new(true);

/// Sets whether [`record_turn_query`] records the prompt onto the turn span.
///
/// Process-wide and ordered with every other call: the last call before a
/// turn's query is assembled decides that turn. Call it before the first
/// run; a host with no prompt-capturing sink calls `set_prompt_capture(false)`
/// once at startup.
pub fn set_prompt_capture(on: bool) {
    PROMPT_CAPTURE.store(on, Ordering::Relaxed);
}

/// Whether the turn span currently records the prompt.
///
/// The reading a host's self-check pins: `false` after
/// `set_prompt_capture(false)`, `true` by default and after
/// `set_prompt_capture(true)`.
pub fn prompt_capture() -> bool {
    PROMPT_CAPTURE.load(Ordering::Relaxed)
}

/// Whether the turn span carries the turn's input and reply.
///
/// Off by default, so the exported turn span is what it has been since
/// [`PROMPT_CAPTURE`]: `query` when the prompt is captured, and metadata
/// otherwise. Process-wide under the same rules — a host sets it once,
/// before its first run, for the strictest policy it serves — and read
/// back through [`turn_content_capture`].
static TURN_CONTENT: AtomicBool = AtomicBool::new(false);

/// Whether the tool span carries the call's arguments and result.
///
/// Off by default, so the exported tool span is what it has always been:
/// name, call id, outcome, duration and error class. Process-wide like
/// [`TURN_CONTENT`], and read back through [`tool_content_capture`].
static TOOL_CONTENT: AtomicBool = AtomicBool::new(false);

/// The most one recorded content field carries, in bytes, until a host sets
/// its own figure.
///
/// `16 KiB`: generous for a prompt, and far below what one tool result can
/// reach, which is why no unbounded setting exists.
const DEFAULT_CONTENT_MAX_BYTES: usize = 16 * 1024;

/// The most one recorded content field carries, in bytes.
///
/// Starts at [`DEFAULT_CONTENT_MAX_BYTES`], and every record reads the
/// value current at that moment.
static CONTENT_MAX_BYTES: AtomicUsize = AtomicUsize::new(DEFAULT_CONTENT_MAX_BYTES);

/// The redaction pass a host installs over recorded span content.
///
/// A function from the text about to be recorded to the text that is
/// recorded. Held by `Arc`, so a record clones the pass out and runs it
/// unlocked; installed through [`set_content_redactor`].
pub type ContentRedactor = Arc<dyn Fn(&str) -> String + Send + Sync>;

/// The host's redaction pass over recorded content, when it set one.
///
/// Behind a lock because a host may install one while runs are in flight;
/// a record clones the pass out and runs it unlocked, so a slow redactor
/// never holds the switch.
static CONTENT_REDACTOR: Mutex<Option<ContentRedactor>> = Mutex::new(None);

/// Sets whether a turn span carries the turn's input and reply.
///
/// Process-wide like [`set_prompt_capture`], and read at each record as
/// that record is made — the input at the turn's assembly, the
/// instructions at the request, the reply at the response — so a call
/// between two of those moments reaches the later records only. Call it
/// before the first run; a host whose sinks capture no prompt or response
/// leaves it off.
///
/// ```
/// use loopctl::tracing_spans::{set_turn_content_capture, turn_content_capture};
///
/// assert!(!turn_content_capture(), "off by default");
/// set_turn_content_capture(true);
/// assert!(turn_content_capture(), "reads back what was set");
/// set_turn_content_capture(false);
/// ```
pub fn set_turn_content_capture(on: bool) {
    TURN_CONTENT.store(on, Ordering::Relaxed);
}

/// Whether the turn span currently records its content.
///
/// The reading a host's self-check pins: `false` until
/// `set_turn_content_capture(true)`.
pub fn turn_content_capture() -> bool {
    TURN_CONTENT.load(Ordering::Relaxed)
}

/// Sets whether a tool span carries the call's arguments and result.
///
/// The tool span's counterpart of [`set_turn_content_capture`], under the
/// same rules and for the same caller.
///
/// ```
/// use loopctl::tracing_spans::{set_tool_content_capture, tool_content_capture};
///
/// assert!(!tool_content_capture(), "off by default");
/// set_tool_content_capture(true);
/// assert!(tool_content_capture(), "reads back what was set");
/// set_tool_content_capture(false);
/// ```
pub fn set_tool_content_capture(on: bool) {
    TOOL_CONTENT.store(on, Ordering::Relaxed);
}

/// Whether the tool span currently records its content.
///
/// The reading a host's self-check pins: `false` until
/// `set_tool_content_capture(true)`.
pub fn tool_content_capture() -> bool {
    TOOL_CONTENT.load(Ordering::Relaxed)
}

/// Sets the most one recorded content field carries, in bytes.
///
/// Applied at the next record. Zero records nothing at all, with the
/// switches left as they are — the way a host keeps their readings while
/// exporting no text. A field past the cap is cut on a character boundary
/// and followed by a marker naming the full size, in addition to the cap.
///
/// ```
/// use loopctl::tracing_spans::{content_max_bytes, set_content_max_bytes};
///
/// assert_eq!(content_max_bytes(), 16 * 1024, "the default cap");
/// set_content_max_bytes(0);
/// assert_eq!(content_max_bytes(), 0, "reads back what was set");
/// set_content_max_bytes(16 * 1024);
/// ```
pub fn set_content_max_bytes(max: usize) {
    CONTENT_MAX_BYTES.store(max, Ordering::Relaxed);
}

/// The most one recorded content field carries, in bytes.
///
/// `16 KiB` until a host sets its own figure; the reading a host's
/// self-check pins beside the two switches.
#[must_use]
pub fn content_max_bytes() -> usize {
    CONTENT_MAX_BYTES.load(Ordering::Relaxed)
}

/// Sets the redaction pass every recorded content field goes through.
///
/// `None`, the default, records the text as the engine produced it. With
/// a pass set, each field goes through it before the cut — so a host that
/// redacts secrets for one of its sinks can do the same for span content —
/// and the size a cut names is the redacted text's. The pass runs where
/// the record does, on the engine's own thread, so it should be quick.
pub fn set_content_redactor(redactor: Option<ContentRedactor>) {
    *CONTENT_REDACTOR
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = redactor;
}

/// The text a content field records: `None` when the cap leaves nothing,
/// the whole text within the cap, and past it the text cut at the last
/// character boundary the cap contains, followed by a marker naming the cut
/// and the full size. The marker rides in addition to the cap, and the size
/// it names is the redacted text's — what would have been recorded.
fn capped(text: &str) -> Option<Cow<'_, str>> {
    let max = content_max_bytes();
    if max == 0 {
        return None;
    }
    let redacted = redact(text);
    if redacted.len() <= max {
        return Some(redacted);
    }
    let mut end = max;
    while end > 0 && !redacted.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    let full = redacted.len();
    let Some(head) = redacted.get(..end) else {
        return Some(redacted);
    };
    Some(Cow::Owned(format!(
        "{head}\n[loopctl: cut at {end} of {full} bytes]"
    )))
}

/// The text with the host's redaction pass applied, when one is set.
///
/// Borrowed when no pass is set, so a host that records nothing it must
/// not pays no allocation for the switch being on.
fn redact(text: &str) -> Cow<'_, str> {
    let redactor = CONTENT_REDACTOR
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .map(Arc::clone);
    match redactor {
        Some(redact) => Cow::Owned(redact(text)),
        None => Cow::Borrowed(text),
    }
}

/// Whether `span` is the engine's `name` span: that name, on the engine
/// target.
///
/// The guard behind every content record and [`record_turn_model`], so a
/// stray call in another span's scope — a host's own `agent.turn` on
/// another target included — is a no-op rather than a field on the wrong
/// span.
fn is_span(span: &tracing::Span, name: &str) -> bool {
    span.metadata()
        .is_some_and(|meta| meta.name() == name && meta.target() == TARGET)
}

/// Record `text` under `field` on `span`, when `span` is the engine's
/// `name` span and the cap leaves something to record.
///
/// The one record site behind every content function, so the guard, the
/// redaction and the cut cannot diverge between them.
fn record_content(span: &tracing::Span, name: &str, field: &str, text: &str) {
    if !is_span(span, name) {
        return;
    }
    if let Some(value) = capped(text) {
        span.record(field, value.as_ref());
    }
}

/// Records the turn's input onto the current turn span, as `input.value`.
///
/// The same string [`record_turn_query`] records, from the one assembly
/// the engine makes for the turn-start observers, so a collector reading
/// this key and a host reading `query` never disagree about what the turn
/// was asked. Under the turn content switch alone, cut at
/// [`content_max_bytes`]; with the switch off, or outside a turn span, the
/// call records nothing.
pub fn record_turn_input(text: &str) {
    if !turn_content_capture() {
        return;
    }
    record_content(
        &tracing::Span::current(),
        TURN_SPAN,
        fields::INPUT_VALUE,
        text,
    );
}

/// Records the turn's reply onto the current turn span, as `output.value`.
///
/// The model's visible text for the turn, empty when the response held
/// only tool calls, recorded from the same string the response observers
/// receive. A turn that ends before the model answered records nothing
/// here, which says *no reply* rather than *an empty one*. Under the turn
/// content switch alone, cut at [`content_max_bytes`].
pub fn record_turn_output(text: &str) {
    if !turn_content_capture() {
        return;
    }
    record_content(
        &tracing::Span::current(),
        TURN_SPAN,
        fields::OUTPUT_VALUE,
        text,
    );
}

/// Records the run's system instructions onto the current turn span.
///
/// Recorded on every span the run opens for its first turn — where a
/// reader looks for them — and on no later turn's: a first turn deferred
/// to compaction or retried by the overflow salvage opens more than one,
/// and each carries them as each carries `query`. Under the turn content
/// switch alone, cut at [`content_max_bytes`].
pub fn record_system_instructions(text: &str) {
    if !turn_content_capture() {
        return;
    }
    record_content(
        &tracing::Span::current(),
        TURN_SPAN,
        fields::SYSTEM_INSTRUCTIONS,
        text,
    );
}

/// Records a tool call's arguments onto the current tool span.
///
/// The call's input as the model wrote it, serialized. Under the tool
/// content switch alone, cut at [`content_max_bytes`]; with the switch
/// off, or outside a tool span, the call records nothing.
pub fn record_tool_input(text: &str) {
    if !tool_content_capture() {
        return;
    }
    record_content(
        &tracing::Span::current(),
        TOOL_SPAN,
        fields::INPUT_VALUE,
        text,
    );
}

/// Records a tool call's result onto the current tool span.
///
/// The result the model will see, as text — the settled attempt's, so a
/// retried call reports what it settled with. A multipart result renders
/// its text parts alone, and one that is only images records an empty
/// string, which says *no text* rather than *no result*. Under the tool
/// content switch alone, cut at [`content_max_bytes`].
pub fn record_tool_output(text: &str) {
    if !tool_content_capture() {
        return;
    }
    record_content(
        &tracing::Span::current(),
        TOOL_SPAN,
        fields::OUTPUT_VALUE,
        text,
    );
}

/// Records the turn's assembled input onto the current turn span.
///
/// The span opens with `query` unset because the real text is only
/// known once the turn is assembled — steering injections included —
/// and the engine computes that string exactly once, for the turn-start
/// observers; this records it onto the span from the same value, so the
/// two consumers can never disagree about what the turn's input was.
/// Unset is the opening shape, not an empty string: a `tracing` record
/// adds an attribute to an `OTel` span instead of replacing one, so a
/// span that opened with `""` would export both the empty opener and the
/// recorded text under the same key, and a backend that keeps the first
/// occurrence it sees would show an empty input for every turn. A turn
/// that ends before this point exports no `query` at all, which says
/// *never assembled* rather than *assembled as nothing*.
/// The same name check as [`record_turn_end`] keeps stray callers from
/// writing turn text onto someone else's span, and on a host that
/// filters the span away the record is a no-op. With the prompt-capture
/// switch off ([`set_prompt_capture`]) the call returns before the
/// record and the span exports without `query`, exactly as a turn that
/// ended before assembly does.
pub fn record_turn_query(query: &str) {
    if !prompt_capture() {
        return;
    }
    let span = tracing::Span::current();
    if span.metadata().is_none_or(|meta| meta.name() != TURN_SPAN) {
        return;
    }
    span.record(fields::QUERY, query);
}

/// Record the model serving this turn onto its span.
///
/// The run span already names the run's starting model; a fallback
/// chain or a mid-run [`switch_model`](crate::engine::BareLoop::switch_model)
/// can change it, and the turn span is where a per-request reader
/// looks. Called from the turn's request-options assembly — inside
/// the turn span's scope — so [`Span::current`](tracing::Span::current)
/// is that span; the name-and-target guard makes a stray call a
/// no-op rather than a field on the wrong span — a host's own
/// `agent.turn`-named span on another target is never written.
pub fn record_turn_model(model: &str) {
    let span = tracing::Span::current();
    if !is_span(&span, TURN_SPAN) {
        return;
    }
    span.record(fields::REQUEST_MODEL, model);
}

/// Narrate one compaction pass settling.
///
/// Fired once per pass with the before/after context figures and the
/// outcome the machine adopted — [`Applied`](CompactionPassOutcome::Applied)
/// when compacted history was taken (the machine's adoption, not the
/// compactor's success, decides this), [`Noop`](CompactionPassOutcome::Noop)
/// when the pass kept the conversation as it stood,
/// [`Deferred`](CompactionPassOutcome::Deferred) when a threshold pass
/// could not shrink below the line and the turn is served uncompacted,
/// [`Failed`](CompactionPassOutcome::Failed) when the pass errored into
/// the run. Token figures are context counts on the engine's
/// provider-token scale, not usage and not the compaction manager's
/// raw counts: a pass where no compaction ran reports the conversation
/// unchanged (`after == before`), a failed pass that measured reports
/// its figures — the conversation's measured size and, when the pass
/// produced a result the window refused, that result's own — and zeros
/// only when nothing was ever measured.
pub fn event_compaction(
    reason: crate::compact::types::CompactReason,
    tokens_before: u64,
    tokens_after: u64,
    outcome: CompactionPassOutcome,
) {
    let reason = match reason {
        crate::compact::types::CompactReason::Prune => "prune",
        crate::compact::types::CompactReason::ThresholdExceeded => "threshold",
        crate::compact::types::CompactReason::Emergency => "emergency",
        crate::compact::types::CompactReason::Manual => "manual",
    };
    let outcome = outcome.as_str();
    tracing::debug!(
        target: TARGET,
        reason,
        tokens_before,
        tokens_after,
        outcome,
        "loopctl.compaction"
    );
}

/// Narrate accepted guidance joining the next turn.
///
/// Fires at the turn boundary where the steering slot drains: every
/// message accepted since the last boundary enters the pending set
/// ahead of this turn's assembly. The count is messages, not sources —
/// three pushes from one host are three.
pub fn event_steering_drain(count: usize) {
    tracing::debug!(target: TARGET, count, "loopctl.steering_drain");
}

/// Narrate the active model changing.
///
/// Fires after the client accepted the switch — `from` is the model the
/// run was serving, `to` the one it serves now. Model ids only; request
/// content never rides this event.
pub fn event_model_switch(from: &str, to: &str) {
    tracing::debug!(target: TARGET, from, to, "loopctl.model_switch");
}

/// Narrate a failed stream recovered on the non-streaming transport.
///
/// Fires when the turn is served by the `create_message` recovery after
/// streaming exhausted its retry ceiling — the same condition the
/// run's `transport_fallbacks` counter records, at the turn and span
/// a reader is already looking at.
pub fn event_transport_fallback(turn: usize) {
    tracing::debug!(target: TARGET, turn, "loopctl.transport_fallback");
}

/// Narrate an over-window turn's salvage retry being armed.
///
/// Fires when the engine decides to retry a turn the provider refused
/// (or ended at the output cap) by compacting toward `target_tokens`
/// and reissuing — [`Overflow`](SalvageKind::Overflow) for the
/// provider-reported window and [`LengthCut`](SalvageKind::LengthCut)
/// for the silent output-cap shape. Armed, not completed: the
/// compaction may still decline or fail, which the run's own
/// settlement narrates; this event is the decision to retry.
pub fn event_salvage(kind: SalvageKind, turn: usize, target_tokens: u64) {
    let kind = kind.as_str();
    tracing::debug!(
        target: TARGET,
        kind,
        turn,
        target_tokens,
        "loopctl.salvage"
    );
}

/// Narrate the run ending by cancellation.
///
/// Fired once from the run's finalize funnel — whichever arm the cancel
/// won (before the first turn, mid-stream, mid-tool), `turn` is the
/// run's settled turn count at that moment, so a cancel before any turn
/// is `0`. The run span's `outcome` settlement remains the authoritative
/// end state; this event is the timing of the interrupt itself.
pub fn event_cancelled(turn: usize) {
    tracing::debug!(target: TARGET, turn, "loopctl.cancelled");
}

/// Narrate a hook extending a clean run by one turn.
///
/// Fires when a follow-up is accepted — `origin` is the hook-declared
/// id (the `"hook:<name>"` convention), never the injected prompt,
/// which is user content and stays out of telemetry entirely.
pub fn event_hook_followup(origin: &str) {
    tracing::debug!(target: TARGET, origin, "loopctl.hook_followup");
}

/// The settled figures one turn-span settlement records.
///
/// Built wherever a turn ends — the engine's notification funnel — and
/// handed to [`record_turn_end`] (or [`record_turn_end_on`] for a span
/// the driver holds open past the model phase), so the settlement
/// sites and the span writers agree on one shape instead of seven
/// positional figures.
#[derive(Debug, Clone, Copy)]
pub struct TurnSettlement {
    /// Whether the turn reached its intended completion.
    ///
    /// `false` for a hard failure — cancellation, dispatch error, a
    /// recovery-exhausted tool; soft tool errors the model will see
    /// stay `true`.
    pub success: bool,

    /// Whether a pause cut the turn short, which is not a failure.
    ///
    /// `true` for the turn a pause stopped mid-call: `success` reads
    /// `false` for it, and the outcome records [`fields::OUTCOME`]'s
    /// `paused` rather than `error`, so an exporter files the turn as
    /// interrupted by the host, not as broken.
    pub paused: bool,

    /// Wall-clock duration of the settled attempt, in milliseconds.
    ///
    /// Measured by the engine from the attempt's start — the model call
    /// plus the tool phase for a tool-bearing turn — matching the
    /// `duration_ms` metric events' unit.
    pub duration_ms: u64,

    /// Provider-reported input tokens for the attempt.
    ///
    /// The billing figure from the turn-end notification, never the
    /// engine's local estimate; recorded verbatim onto the span.
    pub input_tokens: u64,

    /// Provider-reported output tokens for the attempt.
    ///
    /// The generated-token billing figure, paired with
    /// [`input_tokens`](Self::input_tokens) on every settled turn.
    pub output_tokens: u64,

    /// Cache-read detail, zero where unreported.
    ///
    /// Presence-not-zero: a zero means the provider said nothing about
    /// cache reads, so the span omits the field entirely.
    pub cached_input_tokens: u64,

    /// Cache-write detail, zero where unreported.
    ///
    /// Same presence rule as
    /// [`cached_input_tokens`](Self::cached_input_tokens) — the
    /// cache-creation share, recorded only where reported.
    pub cache_write_tokens: u64,

    /// Reasoning detail inside output, zero where unreported.
    ///
    /// The thinking subset of the output count; recorded only where the
    /// provider reported it.
    pub reasoning_tokens: u64,
}

/// Records a settled turn's outcome and usage on the current span.
///
/// The turn-end boundary knows the figures; the span lives wherever the
/// turn was instrumented. A name check keeps this honest: only an
/// `agent.turn` span is ever written, so the same call from a scope that
/// runs without a turn span (a deferred tool-phase event, an
/// uninstrumented caller) records nothing instead of writing turn facts
/// onto someone else's span. Token figures ride their `OTel GenAI` names
/// directly — the exporter renames nothing.
///
/// The cache and reasoning detail fields follow presence-not-zero:
/// recorded only when the provider reported them (the engine reads
/// zero exactly where no report arrived, so a zero here would say
/// "nothing cached" when the truth is "nothing said"). The headline
/// input and output figures record on every settled turn.
pub fn record_turn_end(settlement: TurnSettlement) {
    record_turn_end_on(&tracing::Span::current(), settlement);
}

/// Records a settled turn's outcome and usage on an explicit span.
///
/// The span-holding twin of [`record_turn_end`]: the driver keeps a
/// tool-bearing turn's span open past the model phase and settles it
/// from the turn-end notification after the tool phase ran, so the
/// record names the span it belongs to instead of relying on whichever
/// span is current where the notification fires. The same name check
/// applies — a foreign span records nothing.
pub fn record_turn_end_on(span: &tracing::Span, settlement: TurnSettlement) {
    let TurnSettlement {
        success,
        paused,
        duration_ms,
        input_tokens,
        output_tokens,
        cached_input_tokens,
        cache_write_tokens,
        reasoning_tokens,
    } = settlement;
    if span.metadata().is_none_or(|meta| meta.name() != TURN_SPAN) {
        return;
    }
    span.record(
        fields::OUTCOME,
        if paused {
            "paused"
        } else if success {
            "ok"
        } else {
            "error"
        },
    );
    span.record(fields::DURATION_MS, duration_ms);
    span.record(fields::USAGE_INPUT_TOKENS, input_tokens);
    span.record(fields::USAGE_OUTPUT_TOKENS, output_tokens);
    if cached_input_tokens != 0 {
        span.record(fields::USAGE_CACHE_READ_INPUT_TOKENS, cached_input_tokens);
    }
    if cache_write_tokens != 0 {
        span.record(fields::USAGE_CACHE_WRITE_INPUT_TOKENS, cache_write_tokens);
    }
    if reasoning_tokens != 0 {
        span.record(fields::RESPONSE_REASONING_TOKENS, reasoning_tokens);
    }
}

/// Records a settled run's outcome on the current `agent.run` span.
///
/// The run-span twin of [`record_turn_end`]: every `run()` exit path —
/// clean completion, error, cancellation, a failed manager reset before
/// the first turn — settles the span with its outcome, the
/// engine-measured duration, and the bounded `error.type` class, so a
/// collector never sees a failed run close as an outcome-less span. The
/// name check keeps stray callers from writing run facts onto someone
/// else's span.
pub fn record_run_end(success: bool, duration_ms: u64, error: Option<&crate::error::LoopError>) {
    let span = tracing::Span::current();
    if span
        .metadata()
        .is_none_or(|meta| meta.name() != AGENT_RUN_SPAN)
    {
        return;
    }
    span.record(fields::OUTCOME, if success { "ok" } else { "error" });
    span.record(fields::DURATION_MS, duration_ms);
    if let Some(err) = error {
        span.record(fields::ERROR_TYPE, error_type(err));
    }
}

/// Classifies a [`LoopError`](crate::error::LoopError) as an `OTel`
/// `error.type` name.
///
/// A bounded set of snake-case class names — never the error message,
/// which carries unbounded user content. Variants the classifier does
/// not name collapse to `"error"`: today that is `FallbackExhausted`,
/// `CompactionFailed`, `CompactionStalled`, `PhaseFailed`, `Reflection`,
/// `UserInputRequired`, `ToolLimitReached`, `ToolRecoveryExhausted`,
/// `Internal`, and `RateLimitEscalation`, plus any variant added later —
/// adding one never changes this function's compilation, and the
/// boundedness `OTel` requires is a property of the code, not of
/// today's enum.
#[must_use]
pub fn error_type(err: &crate::error::LoopError) -> &'static str {
    use crate::error::LoopError as E;
    match err {
        E::Cancelled => "cancelled",
        E::Api(_) => "api",
        E::ToolNotFound { .. } => "tool_not_found",
        E::ToolExecution { .. } => "tool_execution",
        E::InvalidInput(_) => "invalid_input",
        E::MaxTurnsExceeded { .. } => "max_turns_exceeded",
        E::ContextExceeded { .. } => "context_exceeded",
        E::BudgetExhausted { .. } => "budget_exhausted",
        E::LoopDetected { .. } => "loop_detected",
        E::LockPoisoned { .. } => "lock_poisoned",
        E::StreamError(_) => "stream_error",
        E::Config(_) => "config",
        E::Memory(_) => "memory",
        _ => "error",
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::missing_panics_doc)]

    use std::sync::{Arc, Mutex};

    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::{Context, SubscriberExt};

    use super::{
        DEFAULT_CONTENT_MAX_BYTES, TARGET, ToolPreContext, TurnStartContext, content_max_bytes,
        error_type, fields, prompt_capture, record_system_instructions, record_tool_input,
        record_tool_output, record_turn_input, record_turn_model, record_turn_output,
        record_turn_query, set_content_max_bytes, set_content_redactor, set_prompt_capture,
        set_tool_content_capture, set_turn_content_capture, tool_content_capture, tool_span,
        turn_content_capture, turn_span,
    };
    use crate::error::LoopError;

    /// Serializes the switch tests: the capture switches are process-wide
    /// and the crate's tests run in parallel.
    static SWITCH_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Puts the switch back to its default when a test leaves it — by
    /// return or by a failed assertion — so no later test inherits an
    /// off switch.
    struct RestoreCapture;

    impl Drop for RestoreCapture {
        fn drop(&mut self) {
            set_prompt_capture(true);
        }
    }

    /// Puts the content switches, the cap and the redactor back to their
    /// defaults when a test leaves them, on the same terms as
    /// [`RestoreCapture`].
    struct RestoreContent;

    impl Drop for RestoreContent {
        fn drop(&mut self) {
            set_turn_content_capture(false);
            set_tool_content_capture(false);
            set_content_max_bytes(DEFAULT_CONTENT_MAX_BYTES);
            set_content_redactor(None);
        }
    }

    /// A layer that keeps every value recorded on a span as `name=value`.
    ///
    /// String values land verbatim and everything else through `Debug`, so
    /// a test can assert on the exact set a span recorded.
    #[derive(Default)]
    struct RecordCollector {
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl<S: tracing::Subscriber> Layer<S> for RecordCollector {
        fn on_record(
            &self,
            _span: &tracing::span::Id,
            values: &tracing::span::Record<'_>,
            _ctx: Context<'_, S>,
        ) {
            struct Collect<'a>(&'a Mutex<Vec<String>>);

            impl tracing::field::Visit for Collect<'_> {
                fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                    self.push(field, value);
                }

                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    self.push(field, &format!("{value:?}"));
                }
            }

            impl Collect<'_> {
                fn push(&mut self, field: &tracing::field::Field, value: &str) {
                    self.0
                        .lock()
                        .expect("collector lock poisoned")
                        .push(format!("{}={}", field.name(), value));
                }
            }
            values.record(&mut Collect(&self.seen));
        }
    }

    /// Runs `record` inside a fresh turn span under a subscriber that
    /// keeps what the span records, and returns those `name=value`
    /// entries.
    ///
    /// `set_default` is thread-local, so the only records collected are
    /// this span's; the switch lock keeps the switch itself still while
    /// the span is live.
    fn recorded_on_a_turn_span(record: impl FnOnce(&tracing::Span)) -> Vec<String> {
        recorded_within(
            || {
                turn_span(
                    &TurnStartContext {
                        turn: 0,
                        query: String::new(),
                    },
                    uuid::Uuid::nil(),
                )
            },
            record,
        )
    }

    /// As [`recorded_on_a_turn_span`], inside a fresh `agent.tool` span.
    fn recorded_on_a_tool_span(record: impl FnOnce(&tracing::Span)) -> Vec<String> {
        recorded_within(
            || {
                tool_span(
                    &ToolPreContext {
                        prior_run: false,
                        turn: 0,
                        tool: "echo".to_string(),
                        tool_call_id: "call-1".to_string(),
                    },
                    uuid::Uuid::nil(),
                )
            },
            record,
        )
    }

    /// Builds a span with `build` under a subscriber keeping what it
    /// records, runs `record` with that span current, and returns the
    /// `name=value` entries it collected.
    ///
    /// The span is built once the subscriber is the thread's default: one
    /// constructed before that belongs to no subscriber, and records on it
    /// go nowhere.
    fn recorded_within(
        build: impl FnOnce() -> tracing::Span,
        record: impl FnOnce(&tracing::Span),
    ) -> Vec<String> {
        let collector = RecordCollector::default();
        let subscriber = tracing_subscriber::registry().with(RecordCollector {
            seen: Arc::clone(&collector.seen),
        });
        let guard = tracing::subscriber::set_default(subscriber);
        let span = build();
        let entered = span.enter();
        record(&span);
        drop(entered);
        drop(guard);
        collector
            .seen
            .lock()
            .expect("collector lock poisoned")
            .clone()
    }

    #[test]
    fn the_switch_off_keeps_the_prompt_off_the_turn_span() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreCapture;
        set_prompt_capture(true);
        let on = recorded_on_a_turn_span(|_| record_turn_query("secret"));
        assert_eq!(
            on,
            vec![format!("{}=secret", fields::QUERY)],
            "the default records the prompt"
        );
        assert!(prompt_capture(), "the default reads back on");
        set_prompt_capture(false);
        assert!(!prompt_capture(), "the switch reads back off");
        let off = recorded_on_a_turn_span(|span| {
            record_turn_query("secret");
            span.record("outcome", "ok");
        });
        assert_eq!(
            off,
            vec!["outcome=ok".to_string()],
            "an off switch keeps the prompt off the span while the span still records everything else"
        );
    }

    #[test]
    fn a_paused_settlement_records_the_paused_outcome() {
        use super::{TurnSettlement, record_turn_end_on};

        let settlement = |paused: bool| TurnSettlement {
            success: false,
            paused,
            duration_ms: 5,
            input_tokens: 1,
            output_tokens: 1,
            cached_input_tokens: 0,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
        };
        let cut = recorded_on_a_turn_span(|span| record_turn_end_on(span, settlement(true)));
        assert!(
            cut.contains(&format!("{}=paused", fields::OUTCOME)),
            "a turn a pause cut short settles as paused, not as an error: {cut:?}"
        );
        let failed = recorded_on_a_turn_span(|span| record_turn_end_on(span, settlement(false)));
        assert!(
            failed.contains(&format!("{}=error", fields::OUTCOME)),
            "an ordinary failure still settles as an error: {failed:?}"
        );
    }

    #[test]
    fn the_switch_defaults_on_and_reads_back_what_was_set() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreCapture;
        assert!(prompt_capture(), "on by default");
        set_prompt_capture(false);
        assert!(!prompt_capture(), "reads back off");
        set_prompt_capture(true);
        assert!(prompt_capture(), "reads back on");
    }

    #[test]
    fn the_switches_default_off_and_read_back_what_was_set() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreContent;
        assert!(!turn_content_capture(), "the turn switch is off by default");
        assert!(!tool_content_capture(), "the tool switch is off by default");
        assert_eq!(
            content_max_bytes(),
            DEFAULT_CONTENT_MAX_BYTES,
            "and the cap is 16 KiB"
        );
        set_turn_content_capture(true);
        assert!(turn_content_capture(), "the turn switch reads back on");
        set_tool_content_capture(true);
        assert!(tool_content_capture(), "the tool switch reads back on");
        set_content_max_bytes(2_048);
        assert_eq!(
            content_max_bytes(),
            2_048,
            "the cap reads back what was set"
        );
    }

    #[test]
    fn a_turn_span_records_nothing_content_until_the_switch_is_on() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreContent;
        let turn = recorded_on_a_turn_span(|_| {
            record_turn_input("the prompt");
            record_turn_output("the reply");
            record_system_instructions("the system prompt");
        });
        assert!(
            turn.is_empty(),
            "no content leaves a turn span with the switch off: {turn:?}"
        );
        let tool = recorded_on_a_tool_span(|_| {
            record_tool_input("{}");
            record_tool_output("done");
        });
        assert!(
            tool.is_empty(),
            "nor a tool span with its switch off: {tool:?}"
        );
    }

    #[test]
    fn the_turn_switch_puts_the_input_and_the_reply_under_the_named_keys() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreContent;
        set_turn_content_capture(true);
        let recorded = recorded_on_a_turn_span(|_| {
            record_turn_input("the prompt");
            record_turn_output("the reply");
            record_system_instructions("the system prompt");
        });
        assert_eq!(
            recorded,
            vec![
                format!("{}=the prompt", fields::INPUT_VALUE),
                format!("{}=the reply", fields::OUTPUT_VALUE),
                format!("{}=the system prompt", fields::SYSTEM_INSTRUCTIONS),
            ],
            "each function records under its own key, and nothing else"
        );
    }

    #[test]
    fn the_tool_switch_puts_the_arguments_and_the_result_under_the_named_keys() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreContent;
        set_tool_content_capture(true);
        let recorded = recorded_on_a_tool_span(|_| {
            record_tool_input(r#"{"path":"app.log"}"#);
            record_tool_output("the result");
        });
        assert_eq!(
            recorded,
            vec![
                format!("{}={{\"path\":\"app.log\"}}", fields::INPUT_VALUE),
                format!("{}=the result", fields::OUTPUT_VALUE),
            ],
            "the arguments and the result leave under the collector's keys"
        );
    }

    #[test]
    fn content_past_the_cap_is_cut_on_a_character_boundary_and_says_so() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreContent;
        set_turn_content_capture(true);
        set_content_max_bytes(10);
        let recorded = recorded_on_a_turn_span(|_| {
            record_turn_input("abcdefghijKLM");
            record_turn_output("abcdefgh€ijkl");
            record_system_instructions("short");
        });
        assert_eq!(
            recorded,
            vec![
                format!(
                    "{}=abcdefghij\n[loopctl: cut at 10 of 13 bytes]",
                    fields::INPUT_VALUE
                ),
                format!(
                    "{}=abcdefgh\n[loopctl: cut at 8 of 15 bytes]",
                    fields::OUTPUT_VALUE
                ),
                format!("{}=short", fields::SYSTEM_INSTRUCTIONS),
            ],
            "a field past the cap is cut at its last whole character, and only that one"
        );
    }

    #[test]
    fn a_zero_cap_records_nothing() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreContent;
        set_turn_content_capture(true);
        set_content_max_bytes(0);
        let recorded = recorded_on_a_turn_span(|_| {
            record_turn_input("the prompt");
            record_turn_output("");
        });
        assert!(
            recorded.is_empty(),
            "a zero cap records nothing, an empty reply included: {recorded:?}"
        );
    }

    #[test]
    fn an_empty_reply_is_recorded_as_empty_rather_than_left_absent() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreContent;
        set_turn_content_capture(true);
        let recorded = recorded_on_a_turn_span(|_| record_turn_output(""));
        assert_eq!(
            recorded,
            vec![format!("{}=", fields::OUTPUT_VALUE)],
            "a reply with no text is exported as an empty string: the model answered, \
             and said nothing visible"
        );
    }

    #[test]
    fn the_system_instructions_record_on_a_turn_span_under_the_turn_switch() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreContent;
        set_turn_content_capture(true);
        let recorded = recorded_on_a_turn_span(|_| record_system_instructions("the system prompt"));
        assert_eq!(
            recorded,
            vec![format!("{}=the system prompt", fields::SYSTEM_INSTRUCTIONS)],
            "the system prompt leaves under its own key"
        );
        set_turn_content_capture(false);
        set_tool_content_capture(true);
        let tool = recorded_on_a_tool_span(|_| record_system_instructions("the system prompt"));
        assert!(
            tool.is_empty(),
            "the tool switch admits no system instructions: {tool:?}"
        );
    }

    #[test]
    fn a_record_on_another_span_is_a_no_op() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreContent;
        set_turn_content_capture(true);
        set_tool_content_capture(true);
        let every_record = |_: &tracing::Span| {
            record_turn_input("the prompt");
            record_turn_output("the reply");
            record_system_instructions("the system prompt");
            record_tool_input("{}");
            record_tool_output("done");
            record_turn_model("m");
        };
        let on_run = recorded_within(
            || {
                tracing::span!(
                    target: TARGET,
                    tracing::Level::DEBUG,
                    "agent.run",
                    "input.value" = tracing::field::Empty,
                    "output.value" = tracing::field::Empty,
                    "gen_ai.system_instructions" = tracing::field::Empty,
                    "gen_ai.request.model" = tracing::field::Empty,
                )
            },
            every_record,
        );
        assert!(
            on_run.is_empty(),
            "a span of another name is never written, whatever it declares: {on_run:?}"
        );
        let foreign = recorded_within(
            || {
                tracing::span!(
                    target: "elsewhere",
                    tracing::Level::DEBUG,
                    "agent.turn",
                    "input.value" = tracing::field::Empty,
                    "output.value" = tracing::field::Empty,
                    "gen_ai.system_instructions" = tracing::field::Empty,
                    "gen_ai.request.model" = tracing::field::Empty,
                )
            },
            every_record,
        );
        assert!(
            foreign.is_empty(),
            "an engine-named span on another target is never written: {foreign:?}"
        );
    }

    #[test]
    fn a_redactor_runs_over_every_content_field_before_the_cut() {
        let _lock = SWITCH_TEST_LOCK.lock().expect("switch lock poisoned");
        let _restore = RestoreContent;
        set_turn_content_capture(true);
        set_tool_content_capture(true);
        set_content_max_bytes(20);
        set_content_redactor(Some(Arc::new(|text: &str| {
            text.replace("secret", "[redacted]")
        })));
        let turn = recorded_on_a_turn_span(|_| {
            record_turn_input("a secret prompt");
            record_turn_output("a secret reply that runs past the cap");
        });
        assert_eq!(
            turn,
            vec![
                format!("{}=a [redacted] prompt", fields::INPUT_VALUE),
                format!(
                    "{}=a [redacted] reply t\n[loopctl: cut at 20 of 41 bytes]",
                    fields::OUTPUT_VALUE
                ),
            ],
            "every field is redacted first, and the cut then names the redacted size"
        );
        let tool = recorded_on_a_tool_span(|_| {
            record_tool_input(r#"{"k":"secret"}"#);
            record_tool_output("secret done");
        });
        assert_eq!(
            tool,
            vec![
                format!("{}={{\"k\":\"[redacted]\"}}", fields::INPUT_VALUE),
                format!("{}=[redacted] done", fields::OUTPUT_VALUE),
            ],
            "a tool span's content goes through the same pass"
        );
    }

    #[test]
    fn error_type_names_every_bounded_class() {
        let cases: Vec<(LoopError, &str)> = vec![
            (LoopError::Cancelled, "cancelled"),
            (LoopError::Api("boom".to_string()), "api"),
            (
                LoopError::ToolNotFound {
                    tool: "nope".to_string(),
                    available: "echo".to_string(),
                },
                "tool_not_found",
            ),
            (
                LoopError::ToolExecution {
                    tool: "echo".to_string(),
                    message: "kaput".to_string(),
                },
                "tool_execution",
            ),
            (LoopError::InvalidInput("bad".to_string()), "invalid_input"),
            (LoopError::MaxTurnsExceeded { max: 3 }, "max_turns_exceeded"),
            (
                LoopError::ContextExceeded { used: 10, limit: 8 },
                "context_exceeded",
            ),
            (
                LoopError::BudgetExhausted {
                    dimension: crate::budget::BudgetDimension::Tokens,
                    spent: 10,
                    limit: 8,
                },
                "budget_exhausted",
            ),
            (
                LoopError::LoopDetected {
                    message: "spinning".to_string(),
                },
                "loop_detected",
            ),
            (
                LoopError::LockPoisoned {
                    what: "store".to_string(),
                },
                "lock_poisoned",
            ),
            (LoopError::StreamError("reset".to_string()), "stream_error"),
            (LoopError::Config("nope".to_string()), "config"),
            (LoopError::Memory("gone".to_string()), "memory"),
        ];
        for (err, want) in cases {
            assert_eq!(error_type(&err), want, "for {err:?}");
        }
    }

    #[test]
    fn unnamed_variants_collapse_to_the_bounded_fallback() {
        for err in [
            LoopError::FallbackExhausted,
            LoopError::CompactionFailed {
                used: 900,
                limit: 800,
                cause: "summarizer refused".to_string(),
            },
            LoopError::CompactionStalled { used: 900 },
            LoopError::PhaseFailed {
                phase: "reflection".to_string(),
                message: "phase blew up".to_string(),
            },
            LoopError::Reflection("unhandled".to_string()),
            LoopError::UserInputRequired {
                message: "converged".to_string(),
            },
            LoopError::ToolLimitReached {
                message: "session limit".to_string(),
            },
            LoopError::ToolRecoveryExhausted {
                tool: "echo".to_string(),
                attempts: 3,
            },
            LoopError::Internal("unspecified".to_string()),
            LoopError::RateLimitEscalation {
                attempts: 4,
                retry_after: None,
            },
        ] {
            assert_eq!(error_type(&err), "error", "for {err:?}");
        }
    }
}
