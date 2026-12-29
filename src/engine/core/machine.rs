//! The sans-IO agent-loop state machine.
//!
//! [`LoopMachine`] owns every *decision* the loop makes — turn counting,
//! max-turn enforcement, tool-call validity, stop-reason routing, compaction
//! triggering, history accumulation, and the cancellation flag — and performs
//! zero IO. The machine is policy-free and serializes as pure state; the turn
//! budget and compaction thresholds are passed in fresh on each
//! [`next_step`](LoopMachine::next_step) call via [`MachinePolicy`].

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use super::lifecycle::{StopReason, ToolCall};
use crate::compact::types::CompactReason;
use crate::error::LoopError;
use crate::message::{Message, MessagePart, Role, ToolContent};

/// One unit of work the driver must perform before feeding an outcome back.
///
/// Returned by [`LoopMachine::next_step`]. The driver matches on this and, for
/// each non-terminal variant, performs the requested work and feeds the result
/// back into the machine via the matching method ([`LoopMachine::model_response`],
/// [`LoopMachine::tool_results`], [`LoopMachine::compaction_result`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MachineStep {
    /// Request an LLM call over the machine's current [`history`](LoopMachine::history).
    ///
    /// The driver builds the feed (the messages actually sent to the LLM) from
    /// [`LoopMachine::history`], calls the provider, and feeds the completed
    /// [`ModelResponse`] back via [`LoopMachine::model_response`]. `turn` is the
    /// 0-indexed number of the turn being requested.
    CallLLM {
        /// The 0-indexed turn number being requested.
        ///
        /// Starts at `0` on the first call after construction and increments
        /// with each completed model response. The driver can use it to tag
        /// observer events, logs, and rate-limit bookkeeping so each turn is
        /// correlatable back to its request.
        turn: usize,
    },

    /// Request that the driver dispatch these tool calls.
    ///
    /// Each [`PendingToolCall`] may carry a [`preresolved_result`](PendingToolCall::preresolved_result):
    /// when set, the driver returns that content as the tool result *without*
    /// dispatching (used for invalid-tool-call recovery). As each result is
    /// produced, the driver commits it through [`LoopMachine::tool_result`], or
    /// feeds the whole set back through [`LoopMachine::tool_results`] at once.
    /// Each listed call also reports its [`position`](PendingToolCall::position)
    /// in the phase, for a driver that commits by position through
    /// [`LoopMachine::tool_result_at`] — the way to tell apart calls that share
    /// an id.
    CallTools {
        /// The 0-indexed turn number whose tool calls are being dispatched.
        ///
        /// Matches the `turn` of the preceding [`MachineStep::CallLLM`] — the
        /// tools belong to the model response that just completed. The driver
        /// uses it to tag observer events so the LLM and tool events for the
        /// same turn correlate.
        turn: usize,

        /// The calls still awaiting a result, with any preresolved results.
        ///
        /// Exactly the calls the model requested in the preceding
        /// [`MachineStep::CallLLM`], in order, until a result is committed for
        /// one of them; from then on only the calls without a result are
        /// listed, which is what a machine restored in the middle of a tool
        /// phase hands its driver. Entries whose
        /// [`preresolved_result`](PendingToolCall::preresolved_result) is set
        /// should be fed straight back rather than dispatched to a tool.
        calls: Vec<PendingToolCall>,
    },

    /// Request a context compaction pass over the history.
    ///
    /// The machine decides *when* to compact (this step); the driver's
    /// `ContextCompactor` decides *how*. After compacting, the driver feeds the
    /// compacted history back via [`LoopMachine::compaction_result`].
    Compact {
        /// Why compaction was triggered.
        ///
        /// The [`CompactReason`] that caused the machine to emit this step, which
        /// a driver may use to pick a compaction strategy.
        reason: CompactReason,
    },

    /// Terminal — the run is complete.
    ///
    /// The wrapped [`MachineOutcome`] describes *how* the run ended: normal
    /// completion, the max-turn limit, cancellation, or a failure. Once the
    /// machine emits this, every subsequent [`LoopMachine::next_step`] repeats
    /// the same outcome — the machine is finished and accepts no further input.
    Done(MachineOutcome),
}

/// A tool call awaiting dispatch, with an optional preresolved result.
///
/// The machine classifies each model-emitted tool call against the names the
/// driver reported as available ([`ModelResponse::available_tools`]). For a name the
/// driver did not advertise, the machine sets
/// [`preresolved_result`](Self::preresolved_result) to a synthetic error
/// [`Message`]; the driver feeds that back as the tool result without
/// dispatching, so the model learns the name is unknown and can correct itself.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PendingToolCall {
    /// The tool call requested by the model.
    ///
    /// Exactly as the model emitted it — call id, tool name, and JSON input —
    /// to be dispatched against the driver's [`ToolRegistry`](crate::tool::ToolRegistry).
    pub call: ToolCall,

    /// A pre-resolved result for calls suppressed by invalid-tool-call recovery.
    ///
    /// `Some(message)` when the tool name was not in the call's
    /// [`available_tools`](ModelResponse::available_tools): the machine has built a
    /// synthetic error [`Message`] and the driver should feed it back as the
    /// tool result *without* dispatching, so the model learns the name is
    /// unknown and can correct itself. `None` for valid calls, which the driver
    /// dispatchs normally.
    pub preresolved_result: Option<Message>,

    /// Where the call sits in its tool phase, numbered when the machine lists
    /// it.
    ///
    /// Serialized with the call, so a listed step that travels through serde
    /// keeps every call's place. It is the call's index among the phase's
    /// calls, which the machine sets afresh each time it lists the calls still
    /// owed; a snapshot written before the field existed reads zero for every
    /// call, which that renumbering replaces before any driver reads one.
    #[serde(default)]
    position: usize,
}

impl PendingToolCall {
    /// Where this call sits in its tool phase, counting from zero.
    ///
    /// The index among the calls of the model response that requested it — the
    /// same on a machine restored in the middle of its phase, since positions
    /// are numbered by the phase's calls and not by the calls still owed. A
    /// driver hands it back through
    /// [`tool_result_at`](LoopMachine::tool_result_at) so a result lands under
    /// exactly this call, where two calls of one response may share an id. Set
    /// when the machine lists the call in a
    /// [`CallTools`](MachineStep::CallTools) step and serialized with it, so a
    /// step that travels through serde reports the same places; a value
    /// deserialized on its own from data older than the field reads as zero.
    ///
    /// # Examples
    ///
    /// ```
    /// # use loopctl::engine::core::{LoopMachine, MachinePolicy, MachineStep, ModelResponse, PendingToolCall};
    /// # use loopctl::message::{Message, MessagePart, Role, ToolContent};
    /// # let calls = |ids: &[&str]| {
    /// #     let parts = ids.iter().map(|id| {
    /// #         serde_json::json!({"type": "tool_call", "id": id, "name": "read", "input": {}})
    /// #     }).collect::<Vec<_>>();
    /// #     serde_json::from_value::<ModelResponse>(serde_json::json!({
    /// #         "message": {"role": "assistant", "parts": parts},
    /// #         "input_tokens": 0,
    /// #         "output_tokens": 0,
    /// #         "stop_reason": "ToolCall",
    /// #         "available_tools": ["read"],
    /// #     })).expect("a well-formed response")
    /// # };
    /// let policy = MachinePolicy { max_turns: 5, context_window: 0, compact_threshold: 0, auto_compact: false };
    /// let mut machine = LoopMachine::from_history(Vec::new());
    /// machine.accept_input("read the three files");
    /// let _ = machine.next_step(policy);
    /// machine.model_response(calls(&["call-1", "call-2", "call-3"]), 0);
    /// machine.tool_result(Message::new(
    ///     Role::User,
    ///     vec![MessagePart::tool_result("call-1", "read", ToolContent::Text("first".to_string()), false)],
    /// ));
    ///
    /// let MachineStep::CallTools { calls, .. } = machine.next_step(policy) else {
    ///     panic!("two calls are still owed");
    /// };
    /// let positions: Vec<usize> = calls.iter().map(PendingToolCall::position).collect();
    /// assert_eq!(positions, [1, 2], "numbered by the phase's calls, not by the calls still owed");
    /// ```
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }
}

/// A completed model call, fed back to the machine by the driver.
///
/// The driver consumes the provider's stream, accumulates the final assistant
/// [`Message`], and packages it with its usage and stop reason into this
/// struct. Streaming stays driver-side; the machine only ever sees a completed
/// response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelResponse {
    /// The assistant message the model produced.
    ///
    /// The fully-accumulated response, including any text and tool-call [`MessagePart`] parts.
    pub message: Message,

    /// Input tokens reported for this call.
    ///
    /// The prompt-side token count the provider returned for this request.
    pub input_tokens: u64,

    /// Output tokens reported for this call.
    ///
    /// The completion-side token count the provider returned.
    pub output_tokens: u64,

    /// Why the model stopped.
    ///
    /// The provider's [`StopReason`] for this response.
    pub stop_reason: StopReason,

    /// Tool names the driver advertised as available for this call.
    ///
    /// The set of registered tool names the driver sent to the provider for
    /// this turn (e.g. from [`ToolRegistry::tool_names`](crate::tool::ToolRegistry::tool_names)).
    /// A tool call whose name is not in this list is treated as unknown and
    /// given a preresolved error result (see
    /// [`PendingToolCall::preresolved_result`]).
    pub available_tools: Vec<String>,
}

/// The terminal outcome of a run.
///
/// Carried by [`MachineStep::Done`] once [`LoopMachine::next_step`] decides the
/// run is over. Describes *how* it ended and carries the accounting a host needs
/// to log, bill, or report it. Each variant corresponds to one of the machine's
/// terminal conditions; once produced, the outcome is repeated unchanged on
/// every subsequent `next_step` call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MachineOutcome {
    /// The model finished without requesting further tools.
    ///
    /// The normal end state: the last model response carried no tool calls, so
    /// the machine treated it as the final answer. Token and turn totals are
    /// not carried here — the owning `Run` is the
    /// single source for accounting, derived from its `turns` list.
    Completed {
        /// The final text the model produced.
        ///
        /// Concatenation of the text parts of the last assistant message. May be
        /// empty if the model's final message carried only non-text parts.
        final_text: String,
    },

    /// The run was halted because `max_turns` was reached.
    ///
    /// The model kept requesting tools (or otherwise not finishing) until the
    /// turn budget was exhausted, so the machine stopped it rather than loop
    /// indefinitely. Usually a sign the agent isn't converging — raise
    /// `max_turns` or investigate the loop.
    MaxTurnsExceeded,

    /// The run was cancelled.
    ///
    /// A clean, cooperative termination caused by [`LoopMachine::cancel`] (the
    /// driver calls it when its cancellation signal fires). Distinct from
    /// [`Failed`](Self::Failed): cancellation is expected, not an error. The
    /// driver salvages the cancelled run's completed exchanges — the coherent
    /// prefix of the pending buffer — into the committed history and drops
    /// only the incomplete tail; the full discard is reserved for a
    /// conversation that cannot fit the context window, and messages a
    /// mid-run compaction already folded into the committed history always
    /// remain. Carries no extra fields because there is nothing further
    /// to report.
    Cancelled,

    /// The run paused at a step boundary, to be resumed later.
    ///
    /// Not a failure and not an end: the machine is parked in
    /// [`Paused`](MachineState::Paused) with the step it stopped before,
    /// a checkpoint can carry it, and an un-parked machine reads that
    /// step next — the crate's driver resumes it as a new run over the
    /// committed history (see
    /// [`BareLoop::resume`](crate::engine::BareLoop::resume)).
    /// `to_loop_error` maps it to `None` — a paused run returns
    /// from the driver as `Ok`, with the run's `paused_at` saying where.
    /// A driver that finds a parked machine reports this outcome without
    /// touching the state.
    Paused {
        /// The number of turns the run had completed when it paused.
        ///
        /// Counted as the machine counts: a turn is complete once its tool
        /// phase has settled. The same figure the run record's
        /// `paused_at` carries.
        after_turn: usize,
    },

    /// The run failed with an error.
    ///
    /// A driver-side failure the machine was told about (for example a tool
    /// dispatch or LLM call that errored terminally). The wrapped error is typed
    /// so a host can match on it programmatically rather than parsing a string.
    Failed {
        /// The error that terminated the run.
        ///
        /// A host can pattern-match on the [`LoopError`] to recover or report
        /// the specific failure.
        error: LoopError,
    },
}

/// Where the machine is in its request/respond cycle.
///
/// One value is produced at each point in the loop and is also exposed by
/// [`LoopMachine::state`] and the trait method for inspection.
/// It is the machine's own step-protocol bookkeeping, surfaced to observers so
/// a host can see where a run currently is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MachineState {
    /// Ready to request the next model call.
    ///
    /// The starting state, and the state the machine returns to after tool
    /// results or a compaction result are fed back — i.e. whenever it is ready
    /// to call the model again. The driver also reports this as the idle
    /// pre-run state before the first turn.
    Start,

    /// A model call has been requested; awaiting the response.
    ///
    /// Entered when the machine emits [`MachineStep::CallLLM`] and left when the
    /// driver feeds the [`ModelResponse`] back via [`LoopMachine::model_response`].
    AwaitingModel {
        /// The 0-indexed turn number in flight.
        ///
        /// Matches the `turn` carried on the outstanding [`MachineStep::CallLLM`].
        turn: usize,
    },

    /// Tool dispatch has been requested; awaiting the results.
    ///
    /// Entered when the machine emits [`MachineStep::CallTools`] and left when
    /// every call of the phase has its result — committed one at a time through
    /// [`LoopMachine::tool_result`] as the calls complete, or fed back together
    /// through [`LoopMachine::tool_results`]. While some calls are answered and
    /// others are not, the machine stands on this step with only the unanswered
    /// calls listed, which is the state a snapshot of it mid-phase carries.
    AwaitingTools {
        /// The 0-indexed turn number the tool calls belong to.
        ///
        /// Lets a host correlate a dispatch back to the model response that
        /// requested it.
        turn: usize,
    },

    /// A compaction pass has been requested; awaiting the compacted history.
    ///
    /// Entered when the machine emits [`MachineStep::Compact`] and left when the
    /// driver feeds the compacted history back via
    /// [`LoopMachine::compaction_result`].
    AwaitingCompaction {
        /// Why compaction was triggered.
        ///
        /// The [`CompactReason`] carried on the outstanding [`MachineStep::Compact`].
        reason: CompactReason,
    },

    /// The run has terminated.
    ///
    /// The wrapped [`MachineOutcome`] describes how it ended. Once in this
    /// state, the machine accepts no further input.
    Terminal(MachineOutcome),

    /// The run is parked between steps, holding the step it stopped before.
    ///
    /// Set by [`park`](LoopMachine::park) and undone by
    /// [`unpark`](LoopMachine::unpark): the prior state is restored
    /// verbatim, so the next step a driver reads after un-parking is
    /// exactly the one the pause pre-empted. Not terminal — the history
    /// and the turn count are exactly as they were when it parked, and so
    /// is the pending buffer, which the crate's driver commits before
    /// `run()` returns with a pause, so a checkpoint of a parked loop
    /// carries it as history.
    Paused {
        /// The state the machine was in when it parked.
        ///
        /// Restored verbatim by [`unpark`](LoopMachine::unpark), so the
        /// next step a driver reads after it is exactly the one the pause
        /// pre-empted; boxed so the enum's size does not grow with its own
        /// recursion.
        prior: Box<MachineState>,
    },
}

/// Policy inputs passed to [`LoopMachine::next_step`] on each call.
///
/// The machine is policy-free: it tracks state and reports facts. The turn
/// budget and compaction thresholds live here, not on the machine, so the
/// machine serializes as pure state. Build one from your session/run config
/// and pass it fresh each `next_step` call.
#[derive(Debug, Clone, Copy)]
pub struct MachinePolicy {
    /// Maximum turns before the run is capped.
    ///
    /// The turn budget for this run. The machine checks `turns_taken` against
    /// this on every `next_step` call; reaching the cap ends the run with
    /// [`MachineOutcome::MaxTurnsExceeded`].
    pub max_turns: usize,

    /// Model context window in tokens.
    ///
    /// The compaction trigger compares the current context size against this
    /// value (via `compact_threshold`) and the 95% emergency line.
    pub context_window: u64,

    /// Compaction threshold as a percentage of the context window (0–100).
    ///
    /// When `context_tokens` exceeds this percentage of `context_window`
    /// (strictly — exactly at the threshold no pass fires), the machine
    /// emits a [`MachineStep::Compact`] with a threshold-exceeded reason
    /// (if `auto_compact` is `true`).
    pub compact_threshold: u8,

    /// Whether automatic compaction is enabled.
    ///
    /// When `true` the machine emits `Compact` steps once the threshold (or the
    /// 95% emergency line) is reached. When `false` only the emergency line
    /// fires; threshold-compaction is left to the driver.
    pub auto_compact: bool,
}

/// The sans-IO agent-loop state machine — pure state, no policy.
///
/// Owns the append-only history and tracks where the loop is in its
/// request/respond cycle. Construct one with
/// [`LoopMachine::from_history`], then repeatedly call
/// [`Self::next_step`] (passing a fresh [`MachinePolicy`]) and feed the
/// result back. The machine performs no IO and stores no policy — it
/// serializes as pure state.
///
/// # Example
///
/// Driving a machine to completion (illustrative — a real driver performs IO
/// in each arm):
///
/// ```no_run
/// # use loopctl::engine::core::{LoopMachine, MachinePolicy, ModelResponse, MachineStep, MachineOutcome};
/// # use loopctl::message::Message;
/// # fn build_response(_: &LoopMachine) -> ModelResponse { unimplemented!() }
/// let policy = MachinePolicy { max_turns: 10, context_window: 200_000, compact_threshold: 80, auto_compact: true };
/// let mut machine = LoopMachine::from_history(vec![Message::user("Hello")]);
/// loop {
///     match machine.next_step(policy) {
///         MachineStep::CallLLM { .. } => {
///             let response = build_response(&machine);
///             machine.model_response(response, 0);
///         }
///         MachineStep::CallTools { .. } => {
///             machine.tool_results(Vec::new());
///         }
///         MachineStep::Compact { .. } => {
///             let measured_before = 80;
///             machine.compaction_result(machine.history().to_vec(), measured_before, 60);
///         }
///         MachineStep::Done(MachineOutcome::Completed { final_text }) => {
///             assert_eq!(final_text, "Hi there");
///             break;
///         }
///         _ => break,
///     }
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopMachine {
    /// The committed conversation history from previous runs.
    ///
    /// Immutable during a run — the driver derives the LLM feed from
    /// `history + pending`. Only modified by compaction (which replaces it
    /// wholesale with a compacted version), by [`commit_pending`]
    /// (which appends the current run's messages on success), and by
    /// [`salvage_pending`] (which appends the coherent prefix of an
    /// interrupted run).
    ///
    /// [`commit_pending`]: Self::commit_pending
    /// [`salvage_pending`]: Self::salvage_pending
    history: Vec<Message>,

    /// Messages accumulated by the current run.
    ///
    /// The user input, assistant responses, and tool results from the
    /// in-flight run. Cleared by [`accept_input`] at the start of each
    /// run. On success, [`commit_pending`] moves these into `history`; on
    /// cancellation or ordinary failure, [`salvage_pending`] commits the
    /// coherent prefix and drops only the incomplete tail; when the
    /// conversation cannot fit the context window, [`discard_pending`]
    /// clears the buffer instead.
    ///
    /// [`accept_input`]: Self::accept_input
    /// [`commit_pending`]: Self::commit_pending
    /// [`salvage_pending`]: Self::salvage_pending
    /// [`discard_pending`]: Self::discard_pending
    pending: Vec<Message>,

    /// Where the machine is in its request/respond cycle.
    ///
    /// One of [`MachineState`]: ready to call the model, awaiting a model
    /// response, awaiting tool results, awaiting a compaction result, or
    /// terminal. Determines which step [`Self::next_step`] emits next.
    state: MachineState,

    /// How many turns have completed.
    ///
    /// The count of model responses accepted so far. The driver checks this
    /// against the turn budget passed to [`next_step`](Self::next_step);
    /// reaching the cap ends the run with
    /// [`MachineOutcome::MaxTurnsExceeded`].
    turns_taken: usize,

    /// Current context-size estimate, in tokens.
    ///
    /// The machine's view of how large the conversation currently is.
    /// [`next_step`](Self::next_step) compares it against the compaction
    /// policy to decide whether to emit a [`MachineStep::Compact`].
    context_tokens: u64,

    /// Whether [`Self::cancel`] has been called.
    ///
    /// A cancellation request from the driver. Once set, the next
    /// [`Self::next_step`] ends the run with [`MachineOutcome::Cancelled`].
    cancelled: bool,

    /// Tool calls queued for the next [`MachineStep::CallTools`].
    ///
    /// The classified calls (valid vs. unknown tool name) the most recent model
    /// response requested. The list is the tool phase's whole: a call stays in
    /// it, answered or not, until the phase completes, while the `CallTools`
    /// step the next [`Self::next_step`] emits lists only the calls whose
    /// result has not been committed yet.
    pending_tools: Vec<PendingToolCall>,

    /// The calls of the current tool phase that have their result, by position.
    ///
    /// One slot per entry of `pending_tools` once the phase opens: `Some` holds
    /// the message committed for the call at that position through
    /// [`tool_result`](Self::tool_result), `None` a call still owed. When no
    /// slot is empty the phase completes: the slots' parts move into the
    /// pending buffer as one message in call order, and the record is cleared.
    /// A salvage or discard that drops the phase's request clears it too,
    /// since the results could reach the history only beside that request.
    /// Empty on a snapshot written before the field existed, which leaves
    /// every call of the phase owed, the way a restored machine always
    /// re-issued them.
    #[serde(default, skip_serializing_if = "no_committed_results")]
    committed_results: Vec<Option<Message>>,

    /// Where the current tool phase's request sits in the conversation.
    ///
    /// The assistant message [`model_response`](Self::model_response) records
    /// when it opens the phase, by its index in
    /// [`full_history`](Self::full_history) — committed plus pending — at that
    /// moment, where it is the last message. Messages only append after it, and
    /// a commit or a salvage moves a prefix of the pending buffer into the
    /// history without reordering, and a rewrite that keeps the message moves
    /// the index with it (see [`adopt_pruned`](Self::adopt_pruned)), so the
    /// index keeps naming that one message until a salvage's dropped tail, a
    /// discard, or a rewrite removes it. Naming one
    /// message is what tells the request apart from an earlier request that
    /// made the very same calls and from a copy injected beside it. `None`
    /// while no phase is open, and on a snapshot written before the field
    /// existed — such a phase is placed by its calls when exactly one message
    /// carries them, and until then keeps its committed results when a run
    /// ends beneath it and refuses every rewrite of the conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    request_at: Option<usize>,

    /// How many calls of the open tool phase are still owed a result.
    ///
    /// Kept as the phase goes rather than recounted: opening the phase sets it
    /// to the phase's call count and every committed result is counted off it,
    /// so settling a phase one result at a time never walks its calls to learn
    /// whether the last one landed. Cleared whenever the slots are replaced
    /// wholesale — a phase ends, a new run begins, an abandoned phase's results
    /// are dropped — and absent on a restored machine, where the first commit
    /// derives it from the slots. Never serialized: it is derived state.
    #[serde(skip)]
    owed_calls: Option<usize>,

    /// Whether a deferred compaction already served this turn.
    ///
    /// Set when a threshold-triggered pass stalled on a payload that
    /// still fits the window and the driver chose to serve the turn
    /// anyway; the threshold trigger stands down for the rest of the
    /// turn so the loop reaches the model request instead of spinning
    /// compact-defer cycles. The emergency line ignores the latch —
    /// at the window's edge the hard failure still applies — and the
    /// next run boundary clears it so a later trigger retries.
    /// Defaults down, so snapshots serialized before the field
    /// existed deserialize to exactly the pre-change semantic.
    #[serde(default)]
    deferred_compaction: bool,

    /// Where each turn of the current run was requested, in turn order.
    ///
    /// One slot per turn this run has asked the model for. `Some(len)`
    /// is the length of [`full_history`](Self::full_history) at the
    /// moment [`next_step`](Self::next_step) first emitted
    /// [`MachineStep::CallLLM`] for that turn — its input included, but
    /// not any steering the driver drains for the call — and `None` marks
    /// a turn whose address a later shrinking of the history evicted
    /// ([`history_len_at_turn`](Self::history_len_at_turn)). The record
    /// is the current run's alone: [`accept_input`](Self::accept_input)
    /// clears it, because a new run numbers its turns from zero. Empty
    /// on a snapshot written before the field existed, and left out of
    /// one that has recorded nothing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    turn_starts: Vec<Option<usize>>,
}

/// What one pass of [`drop_provider_events`] took from a message list.
///
/// The parts removed are what a downgrade reports; the indexes that went are
/// what the machine rebases [`request_at`](LoopMachine::request_at) by, so a
/// tool phase whose request message survives still knows where it stands.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Stripped {
    /// Provider-event parts removed, over the messages that stayed and the
    /// ones that went alike.
    ///
    /// What a downgrade reports and what tells it whether the conversation
    /// changed at all: a pass that removes nothing leaves every address on
    /// the machine standing.
    pub(crate) parts: usize,

    /// Indexes of the messages that went, in ascending order.
    ///
    /// The messages whose every part was a provider event, so the pass took
    /// the message with the parts. The indexes are of the list as it was
    /// before the pass, which is what lets a caller rebase an index it holds
    /// — the place an open tool phase recorded for its request.
    pub(crate) gone: Vec<usize>,
}

/// Remove every provider-event part from `messages`.
///
/// The downgrade's own edit: a part a build that predates
/// [`ProviderEvent`](crate::message::MessagePart::ProviderEvent) cannot
/// read is dropped, and a message emptied by that drop goes with it — it
/// held nothing but events. A message that was already empty stays: it says
/// what it always said, and the downgrade has no business removing what it
/// never touched. Every other part keeps its order and its content, so the
/// conversation a worker does know reads as it did.
pub(crate) fn drop_provider_events(messages: &mut Vec<Message>) -> Stripped {
    let mut stripped = Stripped::default();
    let mut index = 0usize;
    messages.retain_mut(|message| {
        let before = message.parts.len();
        message
            .parts
            .retain(|part| !matches!(part, MessagePart::ProviderEvent { .. }));
        let dropped = before.saturating_sub(message.parts.len());
        stripped.parts = stripped.parts.saturating_add(dropped);
        let stays = dropped == 0 || !message.parts.is_empty();
        if !stays {
            stripped.gone.push(index);
        }
        index = index.saturating_add(1);
        stays
    });
    stripped
}

impl LoopMachine {
    /// Construct a machine seeded with an existing conversation history.
    ///
    /// The driver calls this at the top of every `run()`, passing the
    /// session's accumulated messages so the model sees prior turns. For a
    /// fresh single-message conversation, pass `vec![Message::user(prompt)]`.
    ///
    /// The machine starts in pure state: zero turns taken this run, zero
    /// context tokens, not cancelled. The turn budget, compaction window,
    /// and policy knobs are not stored — they are passed to
    /// [`next_step`](Self::next_step) on each call so the machine stays
    /// policy-free and serializes as pure state.
    #[must_use]
    pub fn from_history(history: Vec<Message>) -> Self {
        Self {
            history,
            pending: Vec::new(),
            state: MachineState::Start,
            turns_taken: 0,
            context_tokens: 0,
            cancelled: false,
            pending_tools: Vec::new(),
            committed_results: Vec::new(),
            request_at: None,
            owed_calls: None,
            deferred_compaction: false,
            turn_starts: Vec::new(),
        }
    }

    /// Begin a new run on this machine, preserving the accumulated history.
    ///
    /// Pushes the user's input message onto the history, then resets the
    /// per-run state (turn counter and the turn starts it indexes,
    /// context tokens, cancellation flag, pending tools and the results
    /// committed for them, state machine position) so the machine is ready for
    /// a fresh `CallLLM` → tool → ... → `Done` cycle. The conversation
    /// history from previous runs is kept whole, reasoning included:
    /// the request prefix stays byte-stable across runs so
    /// provider-side prefix caching keeps hitting, and only a
    /// compaction pass ages reasoning out of the window.
    ///
    /// This replaces the old pattern of cloning `session.history` into a
    /// fresh `LoopMachine::from_history` at every `run()` call.
    pub fn accept_input(&mut self, input: &str) {
        self.pending.clear();
        self.pending.push(Message::user(input));
        self.state = MachineState::Start;
        self.turns_taken = 0;
        self.context_tokens = 0;
        self.cancelled = false;
        self.pending_tools.clear();
        self.committed_results.clear();
        self.owed_calls = None;
        self.request_at = None;
        self.deferred_compaction = false;
        self.turn_starts.clear();
    }

    /// Reopen a cleanly completed machine for one continuation turn.
    ///
    /// The follow-up counterpart of [`accept_input`](Self::accept_input):
    /// pushes `prompt` as the next user message and returns the machine
    /// to [`Start`](MachineState::Start), while preserving the run-wide
    /// turn counter and context estimate — the continuation's turn
    /// indexes continue the run's sequence and its model calls spend
    /// from the same [`max_turns`](MachinePolicy::max_turns) budget,
    /// so an injected turn never restarts the run it extends. Only a
    /// machine that completed cleanly may be reopened: cancellation,
    /// failure, and budget exhaustion are terminal ends a follow-up
    /// cannot paper over.
    ///
    /// # Panics (debug only)
    ///
    /// In debug builds, panics when the machine is not
    /// [`Terminal`](MachineState::Terminal) with
    /// [`Completed`](MachineOutcome::Completed) — the driver calls
    /// this only after a clean `Done`, and any other caller is a
    /// state-machine violation worth failing fast on.
    pub fn accept_followup(&mut self, prompt: &str) {
        debug_assert!(matches!(
            self.state,
            MachineState::Terminal(MachineOutcome::Completed { .. })
        ));
        self.pending.push(Message::user(prompt));
        self.state = MachineState::Start;
    }

    /// Feed a driver-measured context estimate into the machine.
    ///
    /// The estimate is the payload the provider would receive — history
    /// plus the per-request overhead (system prompt, tool schemas) and,
    /// when known ahead of the call, the turn's transient messages
    /// (contributors, retrieved memories). The driver calls this
    /// whenever that payload grows outside a model response — after
    /// [`Self::accept_input`] at run start, after tool results land,
    /// and before a model call that carries fresh transients — so the
    /// first [`Self::next_step`] sees the true size instead of the zero
    /// `accept_input` reset to. Replaces the current estimate with
    /// `tokens`; performs no state transition, so the compaction
    /// trigger evaluates it on the next [`Self::next_step`]. No effect
    /// once the machine is terminal.
    pub fn set_context_tokens(&mut self, tokens: u64) {
        if self.is_terminal() {
            return;
        }
        self.context_tokens = tokens;
    }

    /// The engine's current context-size estimate, in tokens.
    ///
    /// The exact figure the compaction trigger evaluates: the driver's
    /// estimate of the payload the provider would receive — the
    /// conversation history plus the per-request overhead (system
    /// prompt, tool schemas) and, when known ahead of the call, the
    /// turn's transient messages. The driver refreshes it at run
    /// start, after tool results land, before a model call that
    /// carries fresh transients, and with every model response; a
    /// compaction pass replaces it with the compacted size.
    /// [`accept_input`](Self::accept_input) zeroes it until the
    /// run-start feed. Once the machine is terminal the figure is
    /// frozen at its last value — the setter no-ops there, and this
    /// getter keeps reporting what the run ended with.
    #[must_use]
    pub fn context_tokens(&self) -> u64 {
        self.context_tokens
    }

    /// Return the next step the driver must perform.
    ///
    /// `policy` supplies the turn budget and compaction thresholds the machine
    /// consults to decide between `CallLLM`, `Compact`, and `MaxTurnsExceeded`.
    /// It is not stored — pass it fresh each call from the session/run config.
    ///
    /// This is pure and idempotent: calling it twice with no intervening feed
    /// method ([`Self::model_response`], [`Self::tool_result`],
    /// [`Self::tool_result_at`], [`Self::tool_results`],
    /// [`Self::compaction_result`], [`Self::compaction_noop`],
    /// [`Self::set_context_tokens`], [`Self::cancel`]) returns an equal step.
    /// A [`set_context_tokens`](Self::set_context_tokens) between polls can
    /// change the decision without changing the state — the driver's
    /// deferral re-check relies on exactly that.
    /// Once the machine is terminal, every subsequent call returns
    /// [`MachineStep::Done`] with the same [`MachineOutcome`].
    ///
    /// # Cancellation
    ///
    /// If [`Self::cancel`] has been called, the next call returns
    /// [`MachineStep::Done`] with [`MachineOutcome::Cancelled`]. A parked
    /// machine is asked first: it answers [`Paused`](MachineOutcome::Paused)
    /// whatever the cancelled flag says, until it is un-parked.
    pub fn next_step(&mut self, policy: MachinePolicy) -> MachineStep {
        if matches!(self.state, MachineState::Paused { .. }) {
            return MachineStep::Done(MachineOutcome::Paused {
                after_turn: self.turns_taken,
            });
        }
        if let MachineState::Terminal(outcome) = &self.state {
            let outcome = outcome.clone();
            return MachineStep::Done(outcome);
        }

        if self.cancelled {
            let outcome = MachineOutcome::Cancelled;
            self.state = MachineState::Terminal(outcome.clone());
            return MachineStep::Done(outcome);
        }

        let turn = match &self.state {
            MachineState::AwaitingModel { turn } => *turn,
            _ => self.turns_taken,
        };

        match self.state.clone() {
            MachineState::Start | MachineState::AwaitingModel { .. } => {
                self.request_model(turn, policy)
            }
            MachineState::AwaitingTools { turn, .. } => {
                let calls = self.unanswered_calls();
                MachineStep::CallTools { turn, calls }
            }
            MachineState::AwaitingCompaction { reason } => MachineStep::Compact { reason },
            MachineState::Terminal(outcome) => MachineStep::Done(outcome),
            MachineState::Paused { .. } => MachineStep::Done(MachineOutcome::Paused {
                after_turn: self.turns_taken,
            }),
        }
    }

    /// Produce the step for a model-call request, honoring the turn budget and
    /// the compaction trigger.
    ///
    /// Returns [`MachineOutcome::MaxTurnsExceeded`] when the budget is spent,
    /// [`MachineStep::Compact`] when the context size has crossed the threshold
    /// and auto-compaction is on, or [`MachineStep::CallLLM`] otherwise.
    fn request_model(&mut self, turn: usize, policy: MachinePolicy) -> MachineStep {
        if self.turns_taken >= policy.max_turns {
            let outcome = MachineOutcome::MaxTurnsExceeded;
            self.state = MachineState::Terminal(outcome.clone());
            return MachineStep::Done(outcome);
        }
        if self.is_emergency(policy) {
            let reason = CompactReason::Emergency;
            self.state = MachineState::AwaitingCompaction { reason };
            return MachineStep::Compact { reason };
        }
        if policy.auto_compact && !self.deferred_compaction && self.should_compact(policy) {
            let reason = CompactReason::ThresholdExceeded;
            self.state = MachineState::AwaitingCompaction { reason };
            return MachineStep::Compact { reason };
        }
        self.state = MachineState::AwaitingModel { turn };
        self.note_turn_start(turn);
        MachineStep::CallLLM { turn }
    }

    /// Record where `turn` was requested, once.
    ///
    /// One slot per turn, in turn order. A turn requested again keeps the
    /// boundary of its first request, unless a compaction evicted that
    /// slot in between — then the new request is the one that is recorded.
    fn note_turn_start(&mut self, turn: usize) {
        if turn >= self.turn_starts.len() {
            self.turn_starts.resize(turn.saturating_add(1), None);
        }
        let requested_at = self.full_history_len();
        if let Some(start) = self.turn_starts.get_mut(turn)
            && start.is_none()
        {
            *start = Some(requested_at);
        }
    }

    /// Decide whether the current context size warrants a compaction pass.
    ///
    /// Compares the machine's current context-size estimate against the
    /// configured `compact_threshold` of the model's context window: returns
    /// `true` when the estimate has grown past that fraction of the window,
    /// signalling that the next step should be [`MachineStep::Compact`] rather
    /// than another model call. Returns `false` when compaction is disabled by
    /// a zero threshold or window, or when the context still fits comfortably.
    fn should_compact(&self, policy: MachinePolicy) -> bool {
        if policy.context_window == 0 || policy.compact_threshold == 0 {
            return false;
        }
        let limit = policy
            .context_window
            .saturating_mul(u64::from(policy.compact_threshold))
            / 100;
        self.context_tokens > limit
    }

    /// Whether the context is in the emergency zone (≥ 95% of the window).
    ///
    /// Fires regardless of `auto_compact` or the configured threshold — a
    /// safety net against context overflow.
    fn is_emergency(&self, policy: MachinePolicy) -> bool {
        if policy.context_window == 0 {
            return false;
        }
        self.context_tokens >= policy.context_window.saturating_mul(95) / 100
    }

    /// Feed a completed model call back into the machine.
    ///
    /// The driver calls this after servicing a [`MachineStep::CallLLM`], passing
    /// the model's response. If the response carried no tool calls the run is
    /// complete and the machine becomes terminal with [`MachineOutcome::Completed`];
    /// otherwise the calls are classified (valid vs. unknown tool name), a
    /// result slot is opened for each, and the next [`Self::next_step`] will
    /// request their dispatch via [`MachineStep::CallTools`].
    ///
    /// Prior reasoning stays in the buffers: the request prefix stays
    /// byte-stable across turns so provider-side prefix caching keeps
    /// hitting, and only a compaction pass ages reasoning out. The new
    /// message's own thinking rides its tool loop like every other
    /// part.
    ///
    /// Has no effect once the machine is terminal.
    pub fn model_response(&mut self, response: ModelResponse, context_tokens: u64) {
        if self.is_terminal() {
            return;
        }

        let message = response.message;
        let tool_calls: Vec<ToolCall> = message
            .tool_call_parts()
            .into_iter()
            .map(|(id, tool, input)| ToolCall {
                id: id.to_string(),
                tool: tool.to_string(),
                input: input.clone(),
            })
            .collect();
        let turn_number = self.turns_taken;
        self.deferred_compaction = false;
        self.pending.push(message);
        self.context_tokens = context_tokens;
        self.turns_taken = self.turns_taken.saturating_add(1);

        if tool_calls.is_empty() {
            let final_text = self.pending.last().map_or_default(Message::text_content);
            let outcome = MachineOutcome::Completed { final_text };
            self.state = MachineState::Terminal(outcome);
            return;
        }

        self.pending_tools = tool_calls
            .into_iter()
            .enumerate()
            .map(|(position, call)| Self::classify(call, &response.available_tools, position))
            .collect();
        self.committed_results = vec![None; self.pending_tools.len()];
        self.owed_calls = Some(self.pending_tools.len());
        self.request_at = Some(self.full_history_len().saturating_sub(1));
        self.state = MachineState::AwaitingTools { turn: turn_number };
    }

    /// Adopt a pruned conversation, preserving the buffer split.
    ///
    /// The standalone reclamation pass (no model call, no state
    /// transition — the machine stays wherever it was, typically
    /// [`Start`](MachineState::Start)) rewrites the merged
    /// conversation in place: `messages` replaces
    /// [`full_history`](Self::full_history) with `history_len` messages
    /// committed and the rest pending, the same split the rewrite
    /// started from. The context figure is not touched — the driver
    /// re-feeds it after re-counting the pruned feed. No effect once
    /// the machine is terminal.
    ///
    /// The recorded turn starts
    /// ([`turn_starts`](Self::turn_starts)) survive a rewrite that keeps
    /// the conversation's length, as the reclamation pass does — it
    /// clears a tool result's content where it lies and moves no message
    /// boundary, so every start still addresses its turn. A rewrite of
    /// another length clears them: they would address a conversation
    /// they were never measured against.
    ///
    /// The request of an open tool phase is carried through the rewrite, and
    /// a rewrite that leaves it in doubt is not adopted: nothing is
    /// installed — the conversation, the buffer split, and the recorded turn
    /// starts stay as they were — and the phase stays open on the request by
    /// the place already recorded for it. The rules and their three outcomes
    /// are [`try_adopt_pruned`](Self::try_adopt_pruned)'s; this method is
    /// that one without its answer, for a caller that does nothing with it.
    pub fn adopt_pruned(&mut self, messages: Vec<Message>, history_len: usize) {
        self.try_adopt_pruned(messages, history_len);
    }

    /// Adopt a pruned conversation, and say whether the rewrite was
    /// installed.
    ///
    /// What [`adopt_pruned`](Self::adopt_pruned) does, with the one answer a
    /// caller that acted on the pruned feed needs: `false` when the rewrite
    /// was refused or the machine is terminal, so the conversation stands as
    /// it did and a token figure measured on the unpruned feed is still the
    /// right one; `true` once the rewrite is in place, when the figure to
    /// keep is one recounted from the history as it now stands. A caller
    /// that does nothing with the answer keeps the older method.
    ///
    /// The request of an open tool phase meets the rewrite with one of three
    /// outcomes:
    ///
    /// - **Followed.** A rewrite of the same length that leaves the request
    ///   message exactly where it was is adopted at once — the reclamation
    ///   pass's shape, which clears tool results in place and never touches a
    ///   request. Otherwise the place recorded for the request moves to the
    ///   one message of its content after the rewrite, when the request was
    ///   the one message of that content before it as well.
    /// - **Refused.** An earlier request that made the very same calls, or a
    ///   copy, surviving beside the request or in its place; a request edited
    ///   rather than removed — its calls still in the conversation, no
    ///   message any longer equal to it; a recorded place that addresses no
    ///   message; or a phase restored from a snapshot written before places
    ///   were recorded whose request cannot be placed, because fewer or more
    ///   than one message carry its calls.
    /// - **Retired.** A rewrite after which the request's calls have left the
    ///   conversation ends the phase with them: the results committed for
    ///   the calls and the calls themselves go, and the machine stands on
    ///   [`Start`](MachineState::Start), a parked one parked on it.
    ///
    /// A restored phase is placed before any of this, when exactly one
    /// message of the conversation carries its calls, and is followed from
    /// then on; nothing about what it owes changes.
    pub fn try_adopt_pruned(&mut self, messages: Vec<Message>, history_len: usize) -> bool {
        if self.is_terminal() {
            return false;
        }
        let boundaries_kept = messages.len() == self.full_history_len();
        if !self.follow_phase_request(&messages, boundaries_kept) {
            return false;
        }
        let split = history_len.min(messages.len());
        let mut history = messages;
        let pending = history.split_off(split);
        self.history = history;
        self.pending = pending;
        if !boundaries_kept {
            self.turn_starts.clear();
        }
        true
    }

    /// Feed a batch of tool-result messages back and end the tool phase.
    ///
    /// Over a phase that has committed no result yet, the batch lands as it
    /// always did: every message is appended to the pending buffer as given,
    /// in batch order, and a call the batch left unanswered is dropped
    /// rather than carried. That is the contract for a driver that holds
    /// every result of a phase at once. Once a result has been committed one
    /// at a time — through [`tool_result`](Self::tool_result) or
    /// [`tool_result_at`](Self::tool_result_at), by a driver committing as its
    /// calls complete or on a machine restored in the middle of its phase —
    /// the batch is committed the same way instead: each result lands under
    /// the call it answers and joins the ones already committed in one user
    /// message in call order, and a message that answers no call still owed
    /// is appended as given. Either way the phase is over and the machine
    /// stands on [`Start`](MachineState::Start) — a parked one stays parked,
    /// holding `Start` in place of the tool step, and answers
    /// [`Paused`](MachineOutcome::Paused) to [`next_step`](Self::next_step)
    /// until a driver un-parks it. Has no effect once the machine is
    /// terminal.
    ///
    /// # Examples
    ///
    /// ```
    /// # use loopctl::engine::core::{LoopMachine, MachinePolicy, MachineStep, ModelResponse};
    /// # use loopctl::message::{Message, MessagePart, Role, ToolContent};
    /// # let calls = |ids: &[&str]| {
    /// #     let parts = ids.iter().map(|id| {
    /// #         serde_json::json!({"type": "tool_call", "id": id, "name": "read", "input": {}})
    /// #     }).collect::<Vec<_>>();
    /// #     serde_json::from_value::<ModelResponse>(serde_json::json!({
    /// #         "message": {"role": "assistant", "parts": parts},
    /// #         "input_tokens": 0,
    /// #         "output_tokens": 0,
    /// #         "stop_reason": "ToolCall",
    /// #         "available_tools": ["read"],
    /// #     })).expect("a well-formed response")
    /// # };
    /// let policy = MachinePolicy { max_turns: 5, context_window: 0, compact_threshold: 0, auto_compact: false };
    /// let mut machine = LoopMachine::from_history(Vec::new());
    /// machine.accept_input("read all three files");
    /// let _ = machine.next_step(policy);
    /// machine.model_response(calls(&["call-1", "call-2", "call-3"]), 0);
    ///
    /// let result = |id: &str| {
    ///     Message::new(Role::User, vec![MessagePart::tool_result(id, "read", ToolContent::Text("read".to_string()), false)])
    /// };
    /// machine.tool_result(result("call-1"));
    /// machine.tool_results(vec![result("call-2"), result("call-3")]);
    ///
    /// let assembled = machine.pending().last().expect("the results reached the pending buffer");
    /// assert_eq!(assembled.parts.len(), 3, "one message carrying every result, in call order");
    /// assert!(matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 1 }));
    /// ```
    pub fn tool_results(&mut self, messages: Vec<Message>) {
        if self.is_terminal() {
            return;
        }
        if self.committed_tool_results().next().is_some() {
            for message in messages {
                self.tool_result(message);
            }
        } else {
            self.pending.extend(messages);
        }
        self.finish_tool_phase();
    }

    /// Commit one tool-result message as its call completes.
    ///
    /// Each tool-result part of `message` is committed under the first call of
    /// the current tool phase, in call order, that carries the part's call id
    /// and has no result yet; a part that is not a tool result, or that
    /// answers no pending call, stays with the first result of the same
    /// message. A message none of whose results answers a pending call is
    /// appended to the pending buffer as given and changes nothing else. When
    /// the commit answers the phase's last call, the phase completes: every
    /// committed result reaches the pending buffer as one user message whose
    /// parts follow the order of the calls they answer, the calls are
    /// cleared, and the machine returns to [`Start`](MachineState::Start). A
    /// driver that dispatches calls one at a time commits each result here as
    /// it completes, so a machine serialized mid-phase lists only the calls
    /// still owed when [`next_step`](Self::next_step) is asked for them again.
    /// A driver whose results may arrive out of call order, or whose model may
    /// repeat an id within one response, commits by position through
    /// [`tool_result_at`](Self::tool_result_at) instead. A parked machine stays
    /// parked through all of it: one parked on its
    /// tool step is parked on [`Start`](MachineState::Start) once the phase
    /// completes, until it is resumed. Has no effect once the machine is
    /// terminal.
    ///
    /// # Examples
    ///
    /// ```
    /// # use loopctl::engine::core::{LoopMachine, MachinePolicy, MachineStep, ModelResponse};
    /// # use loopctl::message::{Message, MessagePart, Role, ToolContent};
    /// # let calls = |ids: &[&str]| {
    /// #     let parts = ids.iter().map(|id| {
    /// #         serde_json::json!({"type": "tool_call", "id": id, "name": "read", "input": {}})
    /// #     }).collect::<Vec<_>>();
    /// #     serde_json::from_value::<ModelResponse>(serde_json::json!({
    /// #         "message": {"role": "assistant", "parts": parts},
    /// #         "input_tokens": 0,
    /// #         "output_tokens": 0,
    /// #         "stop_reason": "ToolCall",
    /// #         "available_tools": ["read"],
    /// #     })).expect("a well-formed response")
    /// # };
    /// let policy = MachinePolicy { max_turns: 5, context_window: 0, compact_threshold: 0, auto_compact: false };
    /// let mut machine = LoopMachine::from_history(Vec::new());
    /// machine.accept_input("read both files");
    /// let _ = machine.next_step(policy);
    /// machine.model_response(calls(&["call-1", "call-2"]), 0);
    ///
    /// machine.tool_result(Message::new(
    ///     Role::User,
    ///     vec![MessagePart::tool_result("call-1", "read", ToolContent::Text("first".to_string()), false)],
    /// ));
    /// assert_eq!(machine.committed_tool_results().count(), 1, "one call is answered");
    /// assert!(
    ///     matches!(machine.next_step(policy), MachineStep::CallTools { calls, .. } if calls.len() == 1),
    ///     "only the second call is still owed"
    /// );
    /// ```
    pub fn tool_result(&mut self, message: Message) {
        if self.is_terminal() {
            return;
        }
        let owed = self.owed_call_count();
        if let Some(answered) = self.commit_tool_result(&message) {
            self.settle_commit(owed, answered);
            return;
        }
        self.pending.push(message);
    }

    /// Commit one tool-result message under the call at `position` of the
    /// current tool phase.
    ///
    /// For a driver that knows which call a result answers and cannot always
    /// tell by id: a provider that leaves no id on a call decodes every such
    /// call of a response with the same id, and a result committed by id lands
    /// under the first of them still owed — the wrong one as soon as results
    /// arrive out of call order. `position` is the place the call reported
    /// through [`PendingToolCall::position`] when the machine listed it, and
    /// the message is stored whole as that call's result. A position the phase
    /// does not have, or a call that already holds a result, takes nothing:
    /// the message is appended to the pending buffer as given. When the commit
    /// answers the phase's last call, the phase completes as after
    /// [`tool_result`](Self::tool_result): the committed results reach the
    /// pending buffer as one user message in call order, and a parked machine
    /// stays parked on [`Start`](MachineState::Start). Has no effect once the
    /// machine is terminal.
    ///
    /// # Examples
    ///
    /// ```
    /// # use loopctl::engine::core::{LoopMachine, MachinePolicy, ModelResponse};
    /// # use loopctl::message::{Message, MessagePart, Role, ToolContent};
    /// # let calls = |ids: &[&str]| {
    /// #     let parts = ids.iter().map(|id| {
    /// #         serde_json::json!({"type": "tool_call", "id": id, "name": "read", "input": {}})
    /// #     }).collect::<Vec<_>>();
    /// #     serde_json::from_value::<ModelResponse>(serde_json::json!({
    /// #         "message": {"role": "assistant", "parts": parts},
    /// #         "input_tokens": 0,
    /// #         "output_tokens": 0,
    /// #         "stop_reason": "ToolCall",
    /// #         "available_tools": ["read"],
    /// #     })).expect("a well-formed response")
    /// # };
    /// let policy = MachinePolicy { max_turns: 5, context_window: 0, compact_threshold: 0, auto_compact: false };
    /// let mut machine = LoopMachine::from_history(Vec::new());
    /// machine.accept_input("read the three files");
    /// let _ = machine.next_step(policy);
    /// // A provider that leaves no id on a call gives all three the same one.
    /// machine.model_response(calls(&["", "", ""]), 0);
    ///
    /// let result = |text: &str| {
    ///     Message::new(Role::User, vec![MessagePart::tool_result("", "read", ToolContent::Text(text.to_string()), false)])
    /// };
    /// // The third call finishes first, then the first, then the second.
    /// machine.tool_result_at(2, result("third"));
    /// machine.tool_result_at(0, result("first"));
    /// machine.tool_result_at(1, result("second"));
    ///
    /// let texts: Vec<String> = machine
    ///     .pending()
    ///     .last()
    ///     .expect("the phase completed")
    ///     .parts
    ///     .iter()
    ///     .filter_map(|part| match part {
    ///         MessagePart::ToolResult { output: ToolContent::Text(text), .. } => Some(text.clone()),
    ///         _ => None,
    ///     })
    ///     .collect();
    /// assert_eq!(texts, ["first", "second", "third"], "each result under its own call, in call order");
    /// ```
    pub fn tool_result_at(&mut self, position: usize, message: Message) {
        if self.is_terminal() {
            return;
        }
        if !self.call_is_owed(position) {
            self.pending.push(message);
            return;
        }
        let owed = self.owed_call_count();
        self.open_slots();
        self.store_result(position, message);
        self.settle_commit(owed, 1);
    }

    /// The results committed so far in the current tool phase, in call order.
    ///
    /// One message per answered call — the message fed through
    /// [`tool_result`](Self::tool_result), carrying the parts that stayed with
    /// its result — in the order of the calls they answer, however the results
    /// arrived. The iterator is empty once the phase completes, because its
    /// results have then moved into the pending buffer, and on a machine that
    /// is not in a tool phase or whose snapshot predates any committed
    /// result. Ending a run empties it only when the cleanup drops the
    /// phase's request: a [`salvage_pending`](Self::salvage_pending) or
    /// [`discard_pending`](Self::discard_pending) that removes that message
    /// drops the results with it. A salvage that keeps the request — one
    /// already in the committed history — leaves the results in place for
    /// the settle still owed.
    ///
    /// # Examples
    ///
    /// ```
    /// # use loopctl::engine::core::{LoopMachine, MachinePolicy, ModelResponse};
    /// # use loopctl::message::{Message, MessagePart, Role, ToolContent};
    /// # let calls = |ids: &[&str]| {
    /// #     let parts = ids.iter().map(|id| {
    /// #         serde_json::json!({"type": "tool_call", "id": id, "name": "read", "input": {}})
    /// #     }).collect::<Vec<_>>();
    /// #     serde_json::from_value::<ModelResponse>(serde_json::json!({
    /// #         "message": {"role": "assistant", "parts": parts},
    /// #         "input_tokens": 0,
    /// #         "output_tokens": 0,
    /// #         "stop_reason": "ToolCall",
    /// #         "available_tools": ["read"],
    /// #     })).expect("a well-formed response")
    /// # };
    /// let policy = MachinePolicy { max_turns: 5, context_window: 0, compact_threshold: 0, auto_compact: false };
    /// let mut machine = LoopMachine::from_history(Vec::new());
    /// machine.accept_input("read all three files");
    /// let _ = machine.next_step(policy);
    /// machine.model_response(calls(&["call-1", "call-2", "call-3"]), 0);
    ///
    /// let result = |id: &str, text: &str| {
    ///     Message::new(Role::User, vec![MessagePart::tool_result(id, "read", ToolContent::Text(text.to_string()), false)])
    /// };
    /// machine.tool_result(result("call-3", "third"));
    /// machine.tool_result(result("call-1", "first"));
    /// let answered: Vec<&str> = machine
    ///     .committed_tool_results()
    ///     .filter_map(|message| match message.parts.first() {
    ///         Some(MessagePart::ToolResult { call_id, .. }) => Some(call_id.as_str()),
    ///         _ => None,
    ///     })
    ///     .collect();
    /// assert_eq!(answered, ["call-1", "call-3"], "committed out of order, listed in call order");
    /// ```
    pub fn committed_tool_results(&self) -> impl Iterator<Item = &Message> {
        self.committed_results.iter().flatten()
    }

    /// Whether the call at `position` of the tool phase is still owed a
    /// result.
    ///
    /// False past the end of the phase. A position without a slot counts as
    /// owed, which is how a snapshot written before the slots existed reads as
    /// a phase where nothing is answered.
    fn call_is_owed(&self, position: usize) -> bool {
        position < self.pending_tools.len()
            && self
                .committed_results
                .get(position)
                .is_none_or(Option::is_none)
    }

    /// The first call still owed that carries `call_id`.
    ///
    /// Searched in call order from the start of the phase, so a model that
    /// repeated an id has each of its calls answered in turn. `None` when no
    /// call still owed carries the id.
    fn first_call_owed_with(&self, call_id: &str) -> Option<usize> {
        self.pending_tools
            .iter()
            .enumerate()
            .find(|(position, pending)| pending.call.id == call_id && self.call_is_owed(*position))
            .map(|(position, _)| position)
    }

    /// Give the phase a slot for each of its calls.
    ///
    /// A no-op once the slots are aligned. A snapshot written before they
    /// existed opens with none, and its first commit aligns them as if the
    /// phase had just opened.
    fn open_slots(&mut self) {
        if self.committed_results.len() < self.pending_tools.len() {
            self.committed_results
                .resize(self.pending_tools.len(), None);
        }
    }

    /// Store `message` as the result of the call at `position`.
    ///
    /// The whole message is kept, role and parts alike, and nothing is placed
    /// where the phase has no slot — which only a position the machine never
    /// listed can arrange, since an owed call always has or opens one.
    fn store_result(&mut self, position: usize, message: Message) {
        if let Some(slot) = self.committed_results.get_mut(position) {
            *slot = Some(message);
        }
    }

    /// Commit `message` under the calls its results answer, placing each part.
    ///
    /// Returns how many calls the message answered, or `None` when none of its
    /// results answers a call that is still owed and nothing was stored. Each
    /// tool-result part goes under the first call still owed that carries its
    /// id, its slot filled as the pass goes, so a later part with the same id
    /// takes the next such call — a model that repeated an id gets each of its
    /// calls answered in turn. Everything the message carried that answers no
    /// call still owed stays with the first result it did answer.
    fn commit_tool_result(&mut self, message: &Message) -> Option<usize> {
        let role = message.role;
        let mut carried = Vec::new();
        let mut first = None;
        let mut answered = 0_usize;
        for part in &message.parts {
            let MessagePart::ToolResult { call_id, .. } = part else {
                carried.push(part.clone());
                continue;
            };
            let Some(position) = self.first_call_owed_with(call_id) else {
                carried.push(part.clone());
                continue;
            };
            self.open_slots();
            self.store_result(position, Message::new(role, vec![part.clone()]));
            if first.is_none() {
                first = Some(position);
            }
            answered = answered.saturating_add(1);
        }
        let first = first?;
        if let Some(stored) = self
            .committed_results
            .get_mut(first)
            .and_then(Option::as_mut)
        {
            carried.extend(stored.parts.iter().cloned());
            stored.parts = carried;
        }
        Some(answered)
    }

    /// Book a commit that answered `answered` of the `owed` calls the phase
    /// had before it.
    ///
    /// The caller takes the count before the commit so that a count derived
    /// from the slots — a restored machine's, or one an abandoned phase left
    /// behind — is read before the slots change. What is left is kept, and
    /// when none is, the phase ends.
    fn settle_commit(&mut self, owed: usize, answered: usize) {
        let owed = owed.saturating_sub(answered);
        self.owed_calls = Some(owed);
        if owed == 0 {
            self.finish_tool_phase();
        }
    }

    /// How many calls of the tool phase are still owed a result.
    ///
    /// Read off the kept count. Where none is kept — a restored machine, or a
    /// phase whose slots were replaced wholesale — derived once from the slots
    /// and kept from then on. Zero means every call is answered and the phase
    /// is ready to complete.
    fn owed_call_count(&mut self) -> usize {
        if let Some(count) = self.owed_calls {
            return count;
        }
        let count = self
            .pending_tools
            .iter()
            .enumerate()
            .filter(|(position, _)| self.call_is_owed(*position))
            .count();
        self.owed_calls = Some(count);
        count
    }

    /// The calls of the tool phase that are still owed a result.
    ///
    /// The `calls` of the `CallTools` step: each pending call without a
    /// committed slot, in call order, with its preresolved result when it has
    /// one and its [`position`](PendingToolCall::position) set to its place in
    /// the phase. A machine restored mid-phase hands its driver this list, and
    /// only these calls run.
    fn unanswered_calls(&self) -> Vec<PendingToolCall> {
        self.pending_tools
            .iter()
            .enumerate()
            .filter(|(position, _)| self.call_is_owed(*position))
            .map(|(position, pending)| PendingToolCall {
                call: pending.call.clone(),
                preresolved_result: pending.preresolved_result.clone(),
                position,
            })
            .collect()
    }

    /// End the tool phase with whatever results were committed.
    ///
    /// The committed results reach the pending buffer as one user message
    /// whose parts follow the order of the calls they answer — the shape every
    /// provider takes — and the calls are cleared, answered or not. The
    /// machine returns to [`Start`](MachineState::Start), a parked one to
    /// being parked on [`Start`](MachineState::Start) instead of on the tool
    /// step it was holding; the caller has already checked that it is not
    /// terminal.
    fn finish_tool_phase(&mut self) {
        let parts = std::mem::take(&mut self.committed_results)
            .into_iter()
            .flatten()
            .flat_map(|message| message.parts)
            .collect::<Vec<_>>();
        if !parts.is_empty() {
            self.pending.push(Message::new(Role::User, parts));
        }
        self.pending_tools.clear();
        self.owed_calls = None;
        self.request_at = None;
        self.rest_at_start();
    }

    /// End an open tool phase whose request left the conversation.
    ///
    /// The results committed for its calls could reach the history only beside
    /// that request, so they go with it, and the calls with them. The machine
    /// then stands where any ended phase leaves it.
    fn retire_phase(&mut self) {
        self.pending_tools.clear();
        self.committed_results.clear();
        self.owed_calls = None;
        self.request_at = None;
        self.rest_at_start();
    }

    /// Leave the machine on [`Start`](MachineState::Start), a parked one
    /// parked on it in place of the tool step it was holding.
    fn rest_at_start(&mut self) {
        if let MachineState::Paused { prior } = &mut self.state {
            **prior = MachineState::Start;
        } else {
            self.state = MachineState::Start;
        }
    }

    /// Carry the open tool phase's request through a rewrite of the
    /// conversation, and say whether the rewrite may be adopted.
    ///
    /// The outcomes are [`try_adopt_pruned`](Self::try_adopt_pruned)'s. The
    /// request is known by the place recorded for it, or — for a phase
    /// restored from a snapshot written before places were recorded — placed
    /// first by its calls. Identity is content, together with being the one
    /// message of that content in the conversation. `same_length` lets a
    /// rewrite that left the request message exactly where it was skip the
    /// search, which is what keeps the reclamation pass free of it. Nothing
    /// to follow while no phase is open.
    fn follow_phase_request(&mut self, rewritten: &[Message], same_length: bool) -> bool {
        if self.pending_tools.is_empty() {
            return true;
        }
        let conversation = self.full_history();
        if self.request_at.is_none() {
            self.request_at = Self::request_position(&conversation, &self.pending_tools);
        }
        let Some(at) = self.request_at else {
            return false;
        };
        let Some(request) = conversation.get(at) else {
            return false;
        };
        if same_length && Self::same_message(rewritten.get(at), Some(request)) {
            return true;
        }
        let equals = |message: &Message| Self::same_message(Some(message), Some(request));
        let before = conversation
            .iter()
            .filter(|message| equals(message))
            .count();
        let after = rewritten.iter().filter(|message| equals(message)).count();
        match (before, after) {
            (1, 1) => {
                self.request_at = rewritten.iter().position(equals);
                true
            }
            (_, 0) => {
                if rewritten
                    .iter()
                    .any(|message| Self::carries_calls(message, &self.pending_tools))
                {
                    return false;
                }
                self.retire_phase();
                true
            }
            _ => false,
        }
    }

    /// Where the request of the phase `pending` describes sits in `messages`.
    ///
    /// The request is the assistant message that asked for exactly those
    /// calls: the one message that carries the phase's call ids
    /// ([`carries_calls`](Self::carries_calls)). `None` when no message does,
    /// and when more than one does — an earlier request that made the very
    /// same calls is a completed turn, and which of the two is the request
    /// cannot be told.
    fn request_position(messages: &[Message], pending: &[PendingToolCall]) -> Option<usize> {
        let mut found = None;
        for (position, message) in messages.iter().enumerate() {
            if Self::carries_calls(message, pending) {
                if found.is_some() {
                    return None;
                }
                found = Some(position);
            }
        }
        found
    }

    /// Whether `message` is a request for exactly the phase's calls.
    ///
    /// The message's tool calls must be the phase's call ids, as many of
    /// each; their order is not consulted, so a request whose calls were
    /// reordered still carries them. This is the test for whether a phase's
    /// calls are still in a conversation at all — beside
    /// [`request_position`](Self::request_position), which additionally
    /// needs them in one message only — and a rewrite retires a phase only
    /// when no message carries its calls.
    fn carries_calls(message: &Message, pending: &[PendingToolCall]) -> bool {
        let mut carried: Vec<&str> = message
            .tool_call_parts()
            .iter()
            .map(|(id, ..)| *id)
            .collect();
        let mut wanted: Vec<&str> = pending
            .iter()
            .map(|pending| pending.call.id.as_str())
            .collect();
        carried.sort_unstable();
        wanted.sort_unstable();
        carried == wanted
    }

    /// Whether two messages carry the same content.
    ///
    /// `Message` has no equality, so both are compared as the JSON they
    /// serialize to. A message that is missing or does not serialize is
    /// never equal to another.
    fn same_message(left: Option<&Message>, right: Option<&Message>) -> bool {
        match (left, right) {
            (Some(left), Some(right)) => serde_json::to_value(left)
                .is_ok_and(|left| serde_json::to_value(right).is_ok_and(|right| left == right)),
            _ => false,
        }
    }

    /// Inject an arbitrary message into the history.
    ///
    /// The driver calls this to add a message that did not come from a model
    /// response, a tool result, or a compaction pass — for example a host
    /// steering message. The message becomes part
    /// of the record the driver builds the feed from on the next
    /// [`MachineStep::CallLLM`]. Has no effect once the machine is terminal.
    ///
    /// The context estimate is not refreshed here — the machine keeps no
    /// counter. A caller injecting enough content to matter should pair
    /// this with [`set_context_tokens`](Self::set_context_tokens),
    /// measured by whoever owns the token counter; otherwise the next
    /// step's compaction decision runs against the pre-inject estimate.
    pub fn inject(&mut self, message: Message) {
        if self.is_terminal() {
            return;
        }
        self.pending.push(message);
    }

    /// Feed compacted history back into the machine.
    ///
    /// The adopted history is coalesced first: runs of adjacent
    /// assistant messages fold into one (the summary's parts first,
    /// then the tail's), so a summary landing before an
    /// assistant-role preserved tail — the shape strict providers
    /// reject outright — never reaches the machine or the wire.
    ///
    /// The driver calls this after servicing a [`MachineStep::Compact`] that
    /// rewrote the history, passing the compacted history plus two measured
    /// estimates from the same counter: `tokens_before` — the payload the
    /// provider would have received ahead of the compaction pass
    /// (history plus the per-request overhead) — and `tokens_after` —
    /// the same measure of `compacted`. The machine adopts
    /// `tokens_after` as the current context size so it does not
    /// immediately request another compaction. The next
    /// [`Self::next_step`] then requests the deferred
    /// [`MachineStep::CallLLM`].
    ///
    /// Returns whether the compacted history was adopted: `false`
    /// when the machine was already terminal, or when the no-progress
    /// guard — `tokens_after` at or above `tokens_before` — failed the
    /// run with [`LoopError::CompactionStalled`] instead of adopting.
    /// A caller narrating the pass settles on this return value, never
    /// on the compactor's own success. The recorded turn starts go with
    /// the history they addressed — none names a boundary of the
    /// compacted conversation — so the record is cleared, and the turns
    /// requested after the pass start it again.
    pub fn compaction_result(
        &mut self,
        compacted: Vec<Message>,
        tokens_before: u64,
        tokens_after: u64,
    ) -> bool {
        if self.is_terminal() {
            return false;
        }
        if self.terminate_on_no_progress(tokens_before, tokens_after) {
            return false;
        }
        self.history = crate::message::coalesce_adjacent_assistants(compacted);
        self.pending.clear();
        self.turn_starts.clear();
        self.context_tokens = tokens_after;
        self.state = MachineState::Start;
        true
    }

    /// Feed an unchanged compaction result back into the machine.
    ///
    /// The driver calls this after servicing a [`MachineStep::Compact`] that
    /// changed nothing — no compactor ran, a pre-compact hook vetoed the pass,
    /// or the compactor returned the conversation unchanged. The committed
    /// history and the pending buffer are left untouched: feeding the
    /// uncompacted conversation through [`Self::compaction_result`] would
    /// commit the current run's partial messages mid-run, so a later failure
    /// could no longer discard them.
    ///
    /// `tokens_before` and `tokens_after` are the driver's measured
    /// payload estimates ahead of and after the pass (history plus the
    /// per-request overhead; equal in practice,
    /// since nothing changed); the machine adopts `tokens_after` as the
    /// current context size. The same no-progress guard as
    /// [`Self::compaction_result`] applies: when nothing was shaved off, the
    /// machine transitions to [`MachineOutcome::Failed`] with
    /// [`LoopError::CompactionStalled`] — compaction cannot shrink this
    /// conversation below the size that triggered the pass.
    /// Has no effect once the machine is terminal.
    ///
    /// Returns whether the unchanged feed was accepted: `false` when
    /// the machine was already terminal, or when the no-progress guard
    /// — `tokens_after` at or above `tokens_before` — failed the run
    /// with [`LoopError::CompactionStalled`] instead of advancing. A
    /// caller narrating the pass settles on this return value, never
    /// on the pass's own shape.
    pub fn compaction_noop(&mut self, tokens_before: u64, tokens_after: u64) -> bool {
        if self.is_terminal() {
            return false;
        }
        if self.terminate_on_no_progress(tokens_before, tokens_after) {
            return false;
        }
        self.context_tokens = tokens_after;
        self.state = MachineState::Start;
        true
    }

    /// Absorb a stalled pass by serving the next request anyway.
    ///
    /// The companion to [`Self::compaction_noop`] for the case where a
    /// threshold-triggered pass could not shrink the conversation but
    /// the payload still fits the window: the run continues on the
    /// unchanged history instead of dying on the no-progress guard.
    /// The engine calls this only after checking the fit; the 95 %
    /// emergency line keeps its hard failure — a stall at the window's
    /// edge still ends the run, because serving would wedge
    /// every later turn.
    pub fn compaction_deferred(&mut self, tokens_after: u64) {
        if self.is_terminal() {
            return;
        }
        self.context_tokens = tokens_after;
        self.deferred_compaction = true;
        self.state = MachineState::Start;
    }

    /// Fail the run when a compaction feed made no progress.
    ///
    /// Shared guard behind [`Self::compaction_result`] and
    /// [`Self::compaction_noop`]: compares the driver's measured post-pass
    /// token count against its measured pre-pass count of the full history.
    /// When nothing was shaved off, transitions to [`MachineOutcome::Failed`]
    /// with [`LoopError::CompactionStalled`] — the stall wording claims no
    /// token limit, because the honest statement is that this compactor
    /// cannot shrink this conversation, not that a budget was exceeded
    /// (preventing an infinite compaction cycle) — and returns `true`;
    /// returns `false` when the feed may proceed.
    fn terminate_on_no_progress(&mut self, tokens_before: u64, tokens_after: u64) -> bool {
        if tokens_after < tokens_before {
            return false;
        }
        self.state = MachineState::Terminal(MachineOutcome::Failed {
            error: LoopError::CompactionStalled { used: tokens_after },
        });
        true
    }

    /// Mark the run as cancelled.
    ///
    /// The next [`Self::next_step`] returns [`MachineStep::Done`] with
    /// [`MachineOutcome::Cancelled`] — unless the machine is parked, which
    /// answers [`Paused`](MachineOutcome::Paused) until it is un-parked.
    /// This is the state-correctness half of
    /// cancellation: a driver that aborts an in-flight step calls this so the
    /// machine's state reflects the abort rather than resuming the partial step.
    pub fn cancel(&mut self) {
        self.cancelled = true;
    }

    /// Record a terminal failure in the machine's state.
    ///
    /// A driver that hits an unrecoverable error (stream failure, dispatch
    /// error, compaction overflow) calls this so the machine transitions to
    /// [`MachineState::Terminal`] with [`MachineOutcome::Failed`] carrying
    /// `error`. Without this, a serialized machine that errored has no failure
    /// record and would resume as if the error never happened. The driver
    /// still returns the error from `run()`; this call ensures the machine's
    /// own state agrees. Has no effect once the machine is already terminal.
    pub fn fail(&mut self, error: LoopError) {
        if self.is_terminal() {
            return;
        }
        self.state = MachineState::Terminal(MachineOutcome::Failed { error });
    }

    /// Whether [`Self::cancel`] has been called.
    ///
    /// When `true`, the next [`Self::next_step`] goes terminal with
    /// [`MachineOutcome::Cancelled`]. Reports the cancellation request, not
    /// whether the machine is already terminal — use [`Self::is_terminal`] for
    /// that.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled
    }

    /// Remove every provider-event part, for a checkpoint downgrade.
    ///
    /// The conversation a build that predates
    /// [`ProviderEvent`](crate::message::MessagePart::ProviderEvent) can
    /// read: every such part is dropped from the committed history, from the
    /// pending buffer, from the slots an open tool phase has already
    /// answered — a host commits a result through those, and one carrying an
    /// event would be refused by the older reader just the same — and from
    /// the preresolved result a pending call carries, which the machine
    /// builds as a synthetic error part and a host's checkpoint may hold
    /// anything in; a result the drop empties goes, leaving the call with
    /// none and owed to its driver like any other call. A message
    /// emptied by the drop goes with it, and the recorded turn starts go
    /// with them, since no length recorded before the rewrite names a
    /// boundary of the conversation after it.
    ///
    /// An open tool phase keeps its place: the message its request sits at
    /// is rebased by the messages removed ahead of it, and the phase is
    /// closed with no place at all when the request itself was one of them —
    /// left pointing at a message that went, a salvage would read the
    /// phase's answers as belonging to a request the conversation no longer
    /// holds. Answers how many parts were removed.
    pub fn strip_provider_events(&mut self) -> usize {
        let history_len = self.history.len();
        let history = drop_provider_events(&mut self.history);
        let pending = drop_provider_events(&mut self.pending);
        let mut gone = history.gone;
        gone.extend(
            pending
                .gone
                .into_iter()
                .map(|at| at.saturating_add(history_len)),
        );
        if let Some(at) = self.request_at {
            let before = gone.iter().filter(|index| **index < at).count();
            self.request_at = if gone.contains(&at) {
                None
            } else {
                Some(at.saturating_sub(before))
            };
        }
        let mut removed = history.parts.saturating_add(pending.parts);
        for slot in self.committed_results.iter_mut().flatten() {
            let before = slot.parts.len();
            slot.parts
                .retain(|part| !matches!(part, MessagePart::ProviderEvent { .. }));
            removed = removed.saturating_add(before.saturating_sub(slot.parts.len()));
        }
        for pending_call in &mut self.pending_tools {
            let Some(result) = pending_call.preresolved_result.as_mut() else {
                continue;
            };
            let before = result.parts.len();
            result
                .parts
                .retain(|part| !matches!(part, MessagePart::ProviderEvent { .. }));
            let dropped = before.saturating_sub(result.parts.len());
            let emptied = dropped > 0 && result.parts.is_empty();
            removed = removed.saturating_add(dropped);
            if emptied {
                pending_call.preresolved_result = None;
            }
        }
        if removed > 0 {
            self.turn_starts.clear();
        }
        removed
    }

    /// The committed conversation history from previous runs.
    ///
    /// Does not include the current run's pending messages. Use
    /// [`full_history`](Self::full_history) when you need the complete
    /// conversation for an API call.
    #[must_use]
    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// The current run's pending messages, in the order they were added.
    ///
    /// What steering injected and what the run has added since its last
    /// commit; [`history`](Self::history) leaves them out and
    /// [`full_history`](Self::full_history) merges them. Borrowed, so a
    /// check that runs every turn reads them without the clone
    /// `full_history` takes.
    #[must_use]
    pub fn pending(&self) -> &[Message] {
        &self.pending
    }

    /// The full conversation: committed history plus the current run's pending messages.
    ///
    /// Allocates a merged `Vec` each call — use when sending the outbound
    /// `StreamRequest` or when a contributor needs to see the full context.
    #[must_use]
    pub fn full_history(&self) -> Vec<Message> {
        let mut merged = self.history.clone();
        merged.extend_from_slice(&self.pending);
        merged
    }

    /// The length [`full_history`](Self::full_history) would have, without building it.
    ///
    /// Committed plus pending — the measure every turn start is recorded
    /// against. A plain sum, so recording a turn never clones the
    /// conversation just to count it.
    fn full_history_len(&self) -> usize {
        self.history.len().saturating_add(self.pending.len())
    }

    /// Evict every recorded turn start past `len`.
    ///
    /// Called whenever the conversation shrinks — a rewind, a salvage, a
    /// discard — so that no start names a length beyond the history that
    /// remains. A start exactly at `len` stays: the history is then
    /// exactly what that turn was requested on.
    fn evict_turn_starts_past(&mut self, len: usize) {
        for start in &mut self.turn_starts {
            if start.is_some_and(|recorded| recorded > len) {
                *start = None;
            }
        }
    }

    /// Move the current run's pending messages into the committed history.
    ///
    /// Called by the driver on successful run completion. After this,
    /// the pending buffer is empty and the committed history contains the
    /// full conversation. Interrupted runs do not reach this method
    /// whole: the driver either salvages the coherent prefix via
    /// [`salvage_pending`](Self::salvage_pending) (cancellation and
    /// ordinary failure) or clears the buffer via
    /// [`discard_pending`](Self::discard_pending) (the conversation
    /// cannot fit the context window).
    pub fn commit_pending(&mut self) {
        self.history.append(&mut self.pending);
    }

    /// Salvage the current run's pending messages into committed history,
    /// keeping only the coherent prefix.
    ///
    /// Truncates the pending buffer at the last coherent boundary — the
    /// latest position where every assistant tool-call message so far is
    /// followed by results for all of its calls — moves that prefix into
    /// [`history`](Self::history) (the same move
    /// [`commit_pending`](Self::commit_pending) performs), and returns
    /// the dropped incomplete tail. An empty return means the whole run
    /// was coherent: nothing partial was ever recorded, so everything is
    /// kept. The driver calls this when a run ends in cancellation or
    /// ordinary failure, so an interrupted run costs its in-flight turn
    /// rather than its whole conversation;
    /// [`discard_pending`](Self::discard_pending) remains the driver's
    /// path when the conversation itself cannot fit the context window.
    ///
    /// The dropped tail is returned rather than dropped silently, so a
    /// caller that needs to account for the lost turn can. A recorded
    /// turn start that addressed the dropped tail is evicted with it, so
    /// [`history_len_at_turn`](Self::history_len_at_turn) never names a
    /// length past the committed history. A tail that carries the request
    /// of an unfinished tool phase takes the results
    /// [`tool_result`](Self::tool_result) committed for it: they could reach
    /// the history only beside that request, so
    /// [`committed_tool_results`](Self::committed_tool_results) reads empty
    /// once the request is gone. The request is known by the place recorded for
    /// it when the phase opened, so an earlier request that made the very same
    /// calls is not taken for it. A request already in the committed history
    /// is not dropped, and its phase keeps what it has committed.
    ///
    /// ```
    /// use loopctl::engine::core::LoopMachine;
    /// use loopctl::message::{Message, MessagePart, Role};
    ///
    /// let mut machine = LoopMachine::from_history(Vec::new());
    /// machine.accept_input("check the logs");
    /// let call = MessagePart::tool_call(
    ///     "call_1",
    ///     "read",
    ///     serde_json::json!({"path": "app.log"}),
    /// );
    /// machine.inject(Message::new(Role::Assistant, vec![call]));
    ///
    /// let dropped = machine.salvage_pending();
    ///
    /// assert_eq!(
    ///     machine.history().len(),
    ///     1,
    ///     "the prompt survives the interrupted run"
    /// );
    /// assert_eq!(
    ///     dropped.len(),
    ///     1,
    ///     "the unanswered tool-call turn is the dropped tail"
    /// );
    /// ```
    pub fn salvage_pending(&mut self) -> Vec<Message> {
        let keep = Self::last_coherent_len(&self.pending);
        self.drop_results_of_an_abandoned_phase(keep);
        let dropped = self.pending.split_off(keep);
        self.history.append(&mut self.pending);
        self.evict_turn_starts_past(self.history.len());
        dropped
    }

    /// The length of the longest coherent prefix of a pending buffer.
    ///
    /// A prefix is coherent when every assistant tool-call message within
    /// it is followed, somewhere later in the prefix, by a
    /// [`ToolResult`](MessagePart::ToolResult) part for each of its call
    /// ids. The scan walks the buffer once, tracking the ids still
    /// awaiting results; the boundary is the last position after which
    /// none remain open. A trailing assistant message whose dispatch
    /// never completed therefore falls outside the prefix, along with
    /// everything after it.
    fn last_coherent_len(pending: &[Message]) -> usize {
        Self::coherent_cut(pending, pending.len())
    }

    /// The longest coherent prefix of `messages`, bounded by `limit`.
    ///
    /// The same scan [`last_coherent_len`](Self::last_coherent_len)
    /// runs, stopped at `limit`: the boundary is the last position,
    /// no further than `limit`, after which no tool call remains
    /// unanswered. [`rewind_to`](Self::rewind_to) uses it to snap a
    /// requested cut that lands inside a turn down to that turn's
    /// start, so a tool result is never orphaned from its call.
    fn coherent_cut(messages: &[Message], limit: usize) -> usize {
        let mut open: HashSet<&str> = HashSet::new();
        let mut boundary = 0;
        for (idx, message) in messages.iter().enumerate().take(limit) {
            for part in &message.parts {
                match part {
                    MessagePart::ToolCall { id, .. } => {
                        open.insert(id.as_str());
                    }
                    MessagePart::ToolResult { call_id, .. } => {
                        open.remove(call_id.as_str());
                    }
                    _ => {}
                }
            }
            if open.is_empty() {
                boundary = idx.saturating_add(1);
            }
        }
        boundary
    }

    /// Drop committed history past `len`, cutting at a turn boundary.
    ///
    /// The host-side history seam: a host that lets its user replace a
    /// prompt rewinds to the history length it observed before the
    /// superseded turn, and the conversation reads as though that turn
    /// never ran. `len` is a length of
    /// [`history`](Self::history) as previously observed — no message
    /// identity is exposed.
    ///
    /// The cut snaps to a turn boundary: a `len` landing inside a turn
    /// (between a tool call and its result) snaps down to that turn's
    /// start, so the pairing property — no
    /// [`ToolCall`](MessagePart::ToolCall) without its
    /// [`ToolResult`](MessagePart::ToolResult), and never the reverse —
    /// survives the call.
    ///
    /// Bookkeeping: the deferred-compaction latch is cleared (a stale
    /// latch from the dropped tail must not suppress a trigger against
    /// the shorter history); `turns_taken` and `context_tokens` are
    /// per-run figures the next `accept_input` resets, and the
    /// driver's opening estimate re-feeds the token count against the
    /// pruned history — the compaction threshold therefore re-arms
    /// naturally on the next run. A recorded turn start past the cut is
    /// evicted with the messages it addressed; one exactly at the cut
    /// stays, since the history is then exactly what that turn was
    /// requested on. Whatever the host keeps outside
    /// `history()` (the session's system prompt, run records) is not
    /// the machine's to touch and survives untouched.
    ///
    /// # Errors
    ///
    /// [`LoopError::InvalidInput`] when a turn is in flight
    /// (`AwaitingModel`, `AwaitingTools`, or `AwaitingCompaction`) —
    /// cancel the run and let it resolve first — and when the machine is
    /// parked ([`MachineState::Paused`]), whatever it holds: a parked
    /// machine takes no rewind until it is resumed.
    ///
    /// # Example
    ///
    /// ```
    /// # use loopctl::engine::core::LoopMachine;
    /// # use loopctl::message::Message;
    /// let mut machine =
    ///     LoopMachine::from_history(vec![Message::user("a"), Message::assistant("b")]);
    /// let removed = machine.rewind_to(1).expect("a between-runs rewind succeeds");
    /// assert_eq!((removed, machine.history().len()), (1, 1));
    /// ```
    pub fn rewind_to(&mut self, len: usize) -> Result<usize, LoopError> {
        match &self.state {
            MachineState::Start | MachineState::Terminal(_) => {}
            in_flight => {
                return Err(LoopError::InvalidInput(format!(
                    "cannot rewind committed history while a turn is in \
                     flight (state: {in_flight:?}); cancel the run and let \
                     it resolve first"
                )));
            }
        }
        let limit = len.min(self.history.len());
        let cut = Self::coherent_cut(&self.history, limit);
        let removed = self.history.len().saturating_sub(cut);
        if removed == 0 {
            return Ok(0);
        }
        self.history.truncate(cut);
        self.evict_turn_starts_past(cut);
        self.deferred_compaction = false;
        Ok(removed)
    }

    /// Guard for the host-requested manual compaction seam.
    ///
    /// A manual pass rewrites the merged conversation and re-feeds the
    /// machine's context figure — the same kind of wholesale history
    /// change [`rewind_to`](Self::rewind_to) makes — so it is only ever
    /// sound while the machine is at rest: at
    /// [`Start`](MachineState::Start), or in a
    /// [`Terminal`](MachineState::Terminal) state a host may resume
    /// from (the between-runs rest where a `/compact`-style command
    /// finds a long-lived loop, before the next
    /// [`accept_input`](Self::accept_input) resurrects the machine).
    /// Any in-flight state refuses with [`LoopError::InvalidInput`]
    /// naming the state and the cancel-then-resolve path, in
    /// `rewind_to`'s refusal shape — the text is written to be
    /// displayed to the user who asked for the pass.
    ///
    /// Staged input refuses too, and for the same reason in a quieter
    /// shape: [`accept_input`](Self::accept_input) at rest leaves the
    /// host's next prompt in the pending buffer, and a pass compacts
    /// `full_history` — a summary folding that prompt in and the
    /// install committing it would run the user's input for them, or
    /// swallow it into a summary. The contract the seam keeps: a
    /// manual pass compacts committed history only, so a host stages
    /// its input after the pass, not before it.
    ///
    /// # Errors
    ///
    /// [`LoopError::InvalidInput`] when a turn is in flight
    /// (`AwaitingModel`, `AwaitingTools`, or `AwaitingCompaction`) —
    /// cancel the run and let it resolve first — or when input is
    /// staged and unstarted (`Start` with a non-empty pending buffer)
    /// — run the staged turn (which compacts on its own if the feed
    /// needs it) and compact after it.
    ///
    /// # Example
    ///
    /// ```
    /// # use loopctl::engine::core::LoopMachine;
    /// # use loopctl::message::Message;
    /// let machine =
    ///     LoopMachine::from_history(vec![Message::user("a"), Message::assistant("b")]);
    /// machine
    ///     .guard_manual_compaction()
    ///     .expect("a resting machine admits the manual pass");
    /// ```
    pub fn guard_manual_compaction(&self) -> Result<(), LoopError> {
        match &self.state {
            MachineState::Start | MachineState::Terminal(_) => {
                if !self.pending.is_empty() {
                    return Err(LoopError::InvalidInput(format!(
                        "cannot compact committed history while {} staged \
                         message(s) wait to run; run the staged turn first \
                         (it compacts on its own if the feed needs it) and \
                         compact after it",
                        self.pending.len()
                    )));
                }
                Ok(())
            }
            in_flight => Err(LoopError::InvalidInput(format!(
                "cannot compact committed history while a turn is in \
                 flight (state: {in_flight:?}); cancel the run and let \
                 it resolve first"
            ))),
        }
    }

    /// Install the result of a manual compaction pass.
    ///
    /// The terminal-tolerant sibling of
    /// [`adopt_pruned`](Self::adopt_pruned): a host requests a manual
    /// pass while the machine is at rest, and at rest between runs the
    /// machine typically sits [`Terminal`](MachineState::Terminal) —
    /// so unlike the in-run adoption, this install has its effect on a
    /// terminal machine too. `messages` replaces
    /// [`full_history`](Self::full_history) with `history_len` messages
    /// committed and the rest pending (the split the pass started
    /// from), and `context_tokens` — the driver's recount of the
    /// compacted feed — lands as the machine's figure so the host
    /// reports, and the next run's trigger reads, the compacted size
    /// rather than the pre-pass one. The state itself is left where the
    /// guard found it; a terminal machine stays terminal and its next
    /// [`accept_input`](Self::accept_input) re-estimates the counters
    /// the way it always does.
    ///
    /// The install is guarded by
    /// [`guard_manual_compaction`](Self::guard_manual_compaction) and
    /// refuses exactly where the guard refuses, changing nothing: the
    /// method is a public seam in its own right, and an install while
    /// a turn is in flight would drop the outstanding tool-call
    /// message the run still owes results to.
    ///
    /// The committed side of the split is coalesced — the same fold
    /// [`compaction_result`](Self::compaction_result) applies — after
    /// the split, so runs of adjacent assistant messages fold into
    /// one and a summary landing before an assistant preserved tail —
    /// the shape strict providers reject outright — never reaches
    /// history or the wire, while a message the split stages for
    /// pending stays staged exactly where the caller put it: the
    /// fold never pulls a message across the commit boundary.
    ///
    /// Messages beyond `history_len` are installed as pending, not
    /// committed — and a staged tail never rides a request:
    /// [`accept_input`](Self::accept_input), and therefore every
    /// [`Loop::run`](crate::engine::core::Loop::run), clears the
    /// pending buffer before staging its own prompt, discarding the
    /// tail. A direct caller that wants the whole feed committed
    /// passes `history_len` equal to `messages.len()`. The seam's own
    /// engine-driven path stages nothing —
    /// [`guard_manual_compaction`](Self::guard_manual_compaction)
    /// keeps staged input out of the pass, and the driver refuses a
    /// manual pass whose message count outgrew the committed history
    /// it rewrites (see
    /// [`compact_manual`](crate::engine::BareLoop::compact_manual)),
    /// so at rest `messages` is a rewrite of committed history alone
    /// and installs committed whole — the split parameter is the
    /// shape the [`adopt_pruned`](Self::adopt_pruned) family passes
    /// share. Like
    /// [`rewind_to`](Self::rewind_to), a stale `deferred_compaction`
    /// latch is cleared: the shortened feed must re-arm the threshold
    /// check naturally. The recorded turn starts are cleared as well, as
    /// every wholesale rewrite clears them: none names a boundary of the
    /// feed the pass installs.
    ///
    /// # Errors
    ///
    /// [`LoopError::InvalidInput`] exactly where
    /// [`guard_manual_compaction`](Self::guard_manual_compaction)
    /// refuses — a turn in flight, or staged input waiting to run.
    ///
    /// # Example
    ///
    /// ```
    /// # use loopctl::engine::core::LoopMachine;
    /// # use loopctl::message::Message;
    /// let mut machine = LoopMachine::from_history(vec![
    ///     Message::user("a"),
    ///     Message::assistant("b"),
    /// ]);
    /// machine
    ///     .install_manual_compaction(vec![Message::user("a shorter telling")], 2, 5)
    ///     .expect("a resting machine installs the compacted feed");
    /// assert_eq!(machine.history().len(), 1, "the compacted feed is the history now");
    /// assert_eq!(machine.context_tokens(), 5, "the recount lands beside the feed");
    /// ```
    pub fn install_manual_compaction(
        &mut self,
        messages: Vec<Message>,
        history_len: usize,
        context_tokens: u64,
    ) -> Result<(), LoopError> {
        self.guard_manual_compaction()?;
        let split = history_len.min(messages.len());
        let mut history = messages;
        let pending = history.split_off(split);
        self.history = crate::message::coalesce_adjacent_assistants(history);
        self.pending = pending;
        self.turn_starts.clear();
        self.context_tokens = context_tokens;
        self.deferred_compaction = false;
        Ok(())
    }

    /// Discard the current run's pending messages without committing.
    ///
    /// Called by the driver when a run fails because the conversation
    /// cannot fit the context window: committing it back would wedge
    /// every future run against the same overflow, so the committed
    /// history stays clean of the abandoned run's pending messages — no
    /// orphaned tool calls, model responses, or tool results leak into
    /// the next run's context. Cancellation and ordinary failure take
    /// [`salvage_pending`](Self::salvage_pending) instead, which keeps
    /// the completed turns. Messages a mid-run compaction already folded
    /// into the committed history are the exception (see
    /// [`compaction_result`](Self::compaction_result)): a run that
    /// compacts and then fails leaves its compacted trace behind, the
    /// same commit-point property compaction has always had. A recorded
    /// turn start that addressed the discarded buffer is evicted with it,
    /// and an unfinished tool phase whose request is in the buffer loses
    /// the results [`tool_result`](Self::tool_result) committed for it the
    /// same way a salvage's dropped tail does.
    pub fn discard_pending(&mut self) {
        self.drop_results_of_an_abandoned_phase(0);
        self.pending.clear();
        self.evict_turn_starts_past(self.history.len());
    }

    /// Drop the results committed for a tool phase whose request is about to
    /// leave the pending buffer.
    ///
    /// `from` is where the removal starts — a salvage's coherent cut, or zero
    /// for a discard — and is read while the buffer is still whole. The request
    /// is gone when the place the machine recorded for it when the phase opened
    /// lies at or past `history.len() + from`. Then the phase went with the
    /// buffer: its results could reach the history only beside that request,
    /// so they are cleared rather than left for
    /// [`committed_tool_results`](Self::committed_tool_results) to report and
    /// a snapshot to carry. The phase's calls stay listed as they were; the
    /// next run's [`accept_input`](Self::accept_input) clears them.
    fn drop_results_of_an_abandoned_phase(&mut self, from: usize) {
        let removed_from = self.history.len().saturating_add(from);
        if self.request_at.is_some_and(|at| at >= removed_from) {
            self.committed_results.clear();
            self.owed_calls = None;
            self.request_at = None;
        }
    }

    /// The current state of the step protocol.
    ///
    /// A snapshot of where the machine is in its request/respond cycle — useful
    /// for diagnostics, or for a driver that needs to know which feed method is
    /// currently expected.
    #[must_use]
    pub fn state(&self) -> MachineState {
        self.state.clone()
    }

    /// Park the machine where it stands, so a run can resume from this step.
    ///
    /// Only a machine between steps can park: one that is neither
    /// terminal nor already parked. The prior state is kept whole in
    /// [`Paused`](MachineState::Paused); nothing else moves — the history,
    /// the pending buffer, and the turn count stay as they were. Returns
    /// whether the machine was parked.
    pub fn park(&mut self) -> bool {
        if matches!(
            self.state,
            MachineState::Terminal(_) | MachineState::Paused { .. }
        ) {
            return false;
        }
        self.state = MachineState::Paused {
            prior: Box::new(self.state.clone()),
        };
        true
    }

    /// Undo [`park`](Self::park): restore the step the machine stopped
    /// before.
    ///
    /// Returns whether a parked machine was restored; a machine that was
    /// not parked is left untouched.
    pub fn unpark(&mut self) -> bool {
        if let MachineState::Paused { prior } = self.state.clone() {
            self.state = *prior;
            return true;
        }
        false
    }

    /// Whether the machine is parked between steps.
    ///
    /// `true` after [`park`](Self::park) and until
    /// [`unpark`](Self::unpark); a parked machine is not terminal, and
    /// [`next_step`](Self::next_step) on one reports
    /// [`Paused`](MachineOutcome::Paused) without touching the state.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        matches!(self.state, MachineState::Paused { .. })
    }

    /// Number of turns completed so far.
    ///
    /// How many model responses the machine has accepted. Also carried in
    /// [`MachineOutcome::Completed`] and [`MachineOutcome::MaxTurnsExceeded`]
    /// once the run ends.
    #[must_use]
    pub fn turns_taken(&self) -> usize {
        self.turns_taken
    }

    /// The recorded turn starts, in turn order.
    ///
    /// One entry per turn the current run has requested: `Some(len)`
    /// where [`full_history`](Self::full_history) stood at `len`
    /// messages when [`next_step`](Self::next_step) first emitted
    /// [`MachineStep::CallLLM`] for that turn, and `None` for a turn
    /// whose address a rewind or a salvage has since evicted. The record
    /// is the current run's alone — [`accept_input`](Self::accept_input)
    /// clears it — and empty on a machine that has not requested a turn
    /// or on a snapshot written before the field existed. Each start is a
    /// boundary rather than the request's content — see
    /// [`history_len_at_turn`](Self::history_len_at_turn).
    ///
    /// # Examples
    ///
    /// ```
    /// use loopctl::engine::core::{LoopMachine, MachinePolicy, MachineStep};
    ///
    /// let policy = MachinePolicy { max_turns: 5, context_window: 0, compact_threshold: 0, auto_compact: false };
    /// let mut machine = LoopMachine::from_history(Vec::new());
    /// machine.accept_input("first");
    /// assert!(matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 0 }));
    /// assert_eq!(machine.turn_starts(), &[Some(1)], "turn 0 is requested on its prompt alone");
    /// // Polling the same step again records nothing twice.
    /// let _ = machine.next_step(policy);
    /// assert_eq!(machine.turn_starts(), &[Some(1)]);
    /// ```
    #[must_use]
    pub fn turn_starts(&self) -> &[Option<usize>] {
        &self.turn_starts
    }

    /// The history length at which `turn` was first requested, or `None`.
    ///
    /// `Some(len)` is a boundary: the rewind target that restores the
    /// conversation to where the machine stood when it first requested
    /// the turn. It is not the request's exact content. Steering the
    /// driver drains for that call is injected after the length is
    /// recorded and lies past the boundary, and after a tool-output
    /// reclamation pass the boundary survives while the content under it
    /// has been cleared to a marker.
    ///
    /// Applying the target is two steps for a caller driving the machine
    /// directly. Settle the pending buffer first — commit, salvage, or
    /// discard it — because a start counts the pending messages of its
    /// moment while [`rewind_to`](Self::rewind_to) truncates the committed
    /// history alone; then rewind, with the machine at rest or finished,
    /// since a parked machine refuses the cut however settled its buffer
    /// is. A salvage can evict the boundary, so read the target again
    /// once the buffer is settled rather than before. The engine's driver
    /// settles the buffer while finalizing a run, so on a loop at rest
    /// the target applies as it stands.
    ///
    /// `None` is answered for a turn the current run never requested, and
    /// for one whose address a rewind, a salvage, or a compaction evicted:
    /// a length that no longer names where that conversation began is
    /// never handed out. A compaction is the one rewrite that leaves
    /// nothing addressable, so after one only the turns requested later in
    /// the same run have a start.
    ///
    /// # Examples
    ///
    /// ```
    /// use loopctl::engine::core::{LoopMachine, MachinePolicy, MachineStep};
    /// use loopctl::message::Message;
    ///
    /// let policy = MachinePolicy { max_turns: 5, context_window: 0, compact_threshold: 0, auto_compact: false };
    /// let mut machine = LoopMachine::from_history(vec![
    ///     Message::user("first"),
    ///     Message::assistant("done"),
    /// ]);
    /// machine.accept_input("second");
    /// assert!(matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 0 }));
    /// assert_eq!(machine.history_len_at_turn(0), Some(3), "two committed messages and this run's prompt");
    /// assert_eq!(machine.history_len_at_turn(1), None, "no second turn was requested");
    ///
    /// // The turn is answered and the run ends with its messages still pending.
    /// machine.inject(Message::assistant("a draft answer"));
    /// machine.cancel();
    /// let _ = machine.next_step(policy);
    /// // A caller driving the machine directly settles the buffer before
    /// // rewinding, and reads the boundary again once it is settled.
    /// machine.salvage_pending();
    /// let start = machine.history_len_at_turn(0).expect("settling kept turn 0's boundary");
    /// assert_eq!(start, 3);
    /// assert_eq!(machine.rewind_to(start).expect("the machine rests"), 1);
    /// assert_eq!(machine.full_history().len(), start, "the conversation stands where turn 0 was requested");
    /// ```
    #[must_use]
    pub fn history_len_at_turn(&self, turn: usize) -> Option<usize> {
        self.turn_starts.get(turn).and_then(|start| *start)
    }

    /// Whether the machine has reached a terminal outcome.
    ///
    /// `true` once the machine has emitted a [`MachineOutcome`] (completion,
    /// max-turns, cancellation, or failure). Once terminal, the feed methods
    /// (`model_response`, `tool_results`, `compaction_result`) are no-ops and
    /// [`Self::next_step`] keeps returning [`MachineStep::Done`] with the same
    /// outcome.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        matches!(self.state, MachineState::Terminal(_))
    }

    /// Classify a tool call against the advertised available tool names.
    ///
    /// Known names yield a plain [`PendingToolCall`] (`preresolved_result:
    /// None`); unknown names get a synthetic error result so the driver can feed
    /// it back without dispatching.
    fn classify(call: ToolCall, available: &[String], position: usize) -> PendingToolCall {
        let known = available.iter().any(|name| name == &call.tool);
        if known {
            return PendingToolCall {
                call,
                preresolved_result: None,
                position,
            };
        }
        let result = Self::unknown_tool_result(&call);
        PendingToolCall {
            call,
            preresolved_result: Some(result),
            position,
        }
    }

    /// Build the tool-result message returned for an unknown tool call.
    ///
    /// Constructs a user-role [`Message`] carrying a single error tool-result
    /// part that echoes the call's id and names the tool as unavailable. This is
    /// the value placed on [`PendingToolCall::preresolved_result`] so a driver
    /// can feed it straight back to the model — without dispatching — letting
    /// the model learn the name is unknown and correct itself on the next turn.
    fn unknown_tool_result(call: &ToolCall) -> Message {
        let message = format!("tool '{}' is not available", call.tool);
        Message::new(
            Role::User,
            vec![MessagePart::tool_result(
                call.id.clone(),
                call.tool.clone(),
                ToolContent::Text(message),
                true,
            )],
        )
    }
}

/// Whether a tool phase has committed no result, for serde's skip.
///
/// The predicate behind the `skip_serializing_if` of the `committed_results`
/// field: a slot vector holding nothing but `None` is left out of the
/// snapshot, so a phase that has taken no result serializes exactly as a
/// snapshot written before the field did, and resumes with every call owed.
/// The first commit puts a `Some` in a slot, and the field travels from then
/// on.
fn no_committed_results(slots: &[Option<Message>]) -> bool {
    slots.iter().all(Option::is_none)
}

/// Whether a part is a reasoning trace.
///
/// The strip's classification predicate: reasoning is content-scoped,
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn small_machine() -> LoopMachine {
        LoopMachine::from_history(vec![Message::user("hello")])
    }

    fn test_policy(max_turns: usize) -> MachinePolicy {
        MachinePolicy {
            max_turns,
            context_window: 200_000,
            compact_threshold: 80,
            auto_compact: true,
        }
    }

    fn text_response(text: &str, input_tokens: u64, output_tokens: u64) -> ModelResponse {
        ModelResponse {
            message: Message::assistant(text),
            input_tokens,
            output_tokens,
            stop_reason: StopReason::EndTurn,
            available_tools: Vec::new(),
        }
    }

    fn tool_response(tool: &str, available: &[&str], input_tokens: u64) -> ModelResponse {
        let part = MessagePart::tool_call("call_1", tool, Value::Object(serde_json::Map::new()));
        ModelResponse {
            message: Message::new(Role::Assistant, vec![part]),
            input_tokens,
            output_tokens: 10,
            stop_reason: StopReason::ToolCall,
            available_tools: available.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    fn tool_response_with_id(call_id: &str, tool: &str) -> ModelResponse {
        let part = MessagePart::tool_call(call_id, tool, Value::Object(serde_json::Map::new()));
        ModelResponse {
            message: Message::new(Role::Assistant, vec![part]),
            input_tokens: 10,
            output_tokens: 10,
            stop_reason: StopReason::ToolCall,
            available_tools: vec![tool.to_string()],
        }
    }

    fn feed_tool_result(machine: &mut LoopMachine, call_id: &str, tool: &str) {
        machine.tool_results(vec![Message::new(
            Role::User,
            vec![MessagePart::tool_result(
                call_id,
                tool,
                ToolContent::Text("ok".to_string()),
                false,
            )],
        )]);
    }

    fn calls_response(ids: &[&str]) -> ModelResponse {
        let parts = ids
            .iter()
            .map(|id| MessagePart::tool_call(*id, "echo", Value::Object(serde_json::Map::new())))
            .collect();
        ModelResponse {
            message: Message::new(Role::Assistant, parts),
            input_tokens: 10,
            output_tokens: 10,
            stop_reason: StopReason::ToolCall,
            available_tools: vec!["echo".to_string()],
        }
    }

    fn result_message(id: &str, text: &str) -> Message {
        Message::new(
            Role::User,
            vec![MessagePart::tool_result(
                id,
                "echo",
                ToolContent::Text(text.to_string()),
                false,
            )],
        )
    }

    fn result_ids(message: &Message) -> Vec<String> {
        message
            .parts
            .iter()
            .filter_map(|part| match part {
                MessagePart::ToolResult { call_id, .. } => Some(call_id.clone()),
                _ => None,
            })
            .collect()
    }

    fn owed_ids(calls: &[PendingToolCall]) -> Vec<String> {
        calls
            .iter()
            .map(|pending| pending.call.id.clone())
            .collect()
    }

    fn open_phase(ids: &[&str]) -> LoopMachine {
        let mut machine = LoopMachine::from_history(Vec::new());
        machine.accept_input("work");
        let _ = machine.next_step(test_policy(5));
        machine.model_response(calls_response(ids), 0);
        machine
    }

    #[test]
    fn tool_result_commits_one_call_at_a_time() {
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "the phase opens with every call owed"
        );

        machine.tool_result(result_message("call-1", "first"));
        machine.tool_result(result_message("call-2", "second"));

        assert_eq!(machine.committed_tool_results().count(), 2);
        assert_eq!(
            result_ids(machine.committed_tool_results().next().unwrap()),
            ["call-1"],
            "committed results are listed in call order"
        );
        assert!(
            matches!(machine.state(), MachineState::AwaitingTools { turn: 0 }),
            "the phase stays open while a call is owed: {:?}",
            machine.state()
        );
        assert_eq!(
            machine.pending().len(),
            2,
            "the prompt and the request alone: no result reaches the history before the phase completes"
        );
    }

    #[test]
    fn next_step_after_partial_results_lists_only_the_unanswered_calls() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));
        machine.tool_result(result_message("call-2", "second"));

        let MachineStep::CallTools { turn, calls } = machine.next_step(policy) else {
            panic!("the phase is still open: {:?}", machine.state());
        };
        assert_eq!(turn, 0);
        assert_eq!(owed_ids(&calls), ["call-3"], "exactly the unanswered call");
        let MachineStep::CallTools { calls, .. } = machine.next_step(policy) else {
            panic!("a re-poll is the same step");
        };
        assert_eq!(owed_ids(&calls), ["call-3"], "and a re-poll repeats it");
    }

    #[test]
    fn the_phase_completes_when_the_last_call_is_answered() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));
        machine.tool_result(result_message("call-2", "second"));
        machine.tool_result(result_message("call-3", "third"));

        assert!(matches!(machine.state(), MachineState::Start));
        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "the committed results have moved on"
        );
        let pending = machine.pending();
        assert_eq!(
            pending.len(),
            3,
            "the prompt, the request, and one message of results: {pending:?}"
        );
        assert_eq!(pending[2].role, Role::User);
        assert_eq!(result_ids(&pending[2]), ["call-1", "call-2", "call-3"]);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { turn: 1 }
        ));
    }

    #[test]
    fn results_reach_the_history_in_call_order_however_they_were_committed() {
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-3", "third"));
        machine.tool_result(result_message("call-1", "first"));
        assert_eq!(
            machine.committed_tool_results().count(),
            2,
            "a later call's result commits just the same"
        );
        machine.tool_result(result_message("call-2", "second"));

        let assembled = machine.pending().last().unwrap();
        assert_eq!(result_ids(assembled), ["call-1", "call-2", "call-3"]);
        let texts: Vec<String> = assembled
            .parts
            .iter()
            .filter_map(|part| match part {
                MessagePart::ToolResult {
                    output: ToolContent::Text(text),
                    ..
                } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            texts,
            ["first", "second", "third"],
            "each result under its own call"
        );
    }

    #[test]
    fn a_result_lands_under_the_first_call_still_owed_that_carries_its_id() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-1"]);

        machine.tool_result(result_message("call-1", "first"));
        let MachineStep::CallTools { calls, .. } = machine.next_step(policy) else {
            panic!("one of the repeated calls is still owed");
        };
        assert_eq!(owed_ids(&calls), ["call-1"]);

        machine.tool_result(result_message("call-1", "second"));
        let assembled = machine.pending().last().unwrap();
        assert_eq!(result_ids(assembled), ["call-1", "call-1"]);
    }

    #[test]
    fn an_unanswered_call_keeps_its_preresolved_result() {
        let policy = test_policy(5);
        let parts = vec![
            MessagePart::tool_call("call-1", "echo", Value::Object(serde_json::Map::new())),
            MessagePart::tool_call("call-2", "ghost", Value::Object(serde_json::Map::new())),
        ];
        let mut machine = LoopMachine::from_history(Vec::new());
        machine.accept_input("work");
        let _ = machine.next_step(policy);
        machine.model_response(
            ModelResponse {
                message: Message::new(Role::Assistant, parts),
                input_tokens: 10,
                output_tokens: 10,
                stop_reason: StopReason::ToolCall,
                available_tools: vec!["echo".to_string()],
            },
            0,
        );
        machine.tool_result(result_message("call-1", "first"));

        let MachineStep::CallTools { calls, .. } = machine.next_step(policy) else {
            panic!("the unknown call is still owed: {:?}", machine.state());
        };
        assert_eq!(owed_ids(&calls), ["call-2"]);
        let preresolved = calls[0]
            .preresolved_result
            .clone()
            .expect("the owed call keeps its preresolved result");

        machine.tool_result(preresolved);

        let assembled = machine.pending().last().unwrap();
        assert_eq!(
            result_ids(assembled),
            ["call-1", "call-2"],
            "the saved result, then the preresolved one under its own call"
        );
    }

    #[test]
    fn a_message_answering_no_pending_call_is_appended_as_given() {
        let mut machine = open_phase(&["call-1", "call-2"]);

        machine.tool_result(result_message("call-9", "stray"));
        assert_eq!(
            machine.pending().last().unwrap().parts.len(),
            1,
            "appended as given"
        );
        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "and commits nothing"
        );

        machine.tool_result(Message::user("a note"));
        assert_eq!(
            machine.pending().len(),
            4,
            "a non-result message is appended too"
        );
        assert!(
            matches!(machine.state(), MachineState::AwaitingTools { turn: 0 }),
            "both calls stay owed and the phase stays open"
        );
    }

    #[test]
    fn a_message_with_several_results_answers_each_of_their_calls() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        let note = Message::user("a note").parts.into_iter().next().unwrap();
        machine.tool_result(Message::new(
            Role::User,
            vec![
                note,
                MessagePart::tool_result(
                    "call-2",
                    "echo",
                    ToolContent::Text("second".to_string()),
                    false,
                ),
                MessagePart::tool_result(
                    "call-1",
                    "echo",
                    ToolContent::Text("first".to_string()),
                    false,
                ),
            ],
        ));

        let listed: Vec<Vec<String>> = machine.committed_tool_results().map(result_ids).collect();
        assert_eq!(
            listed,
            [vec!["call-1"], vec!["call-2"]],
            "one committed message per answered call, in call order"
        );
        assert_eq!(
            machine.committed_tool_results().next().unwrap().parts.len(),
            1,
            "the note stays with the first result of its message, not with the first call"
        );
        let MachineStep::CallTools { calls, .. } = machine.next_step(policy) else {
            panic!("the third call is still owed");
        };
        assert_eq!(owed_ids(&calls), ["call-3"]);

        machine.tool_result(result_message("call-3", "third"));
        let assembled = machine.pending().last().unwrap();
        assert_eq!(result_ids(assembled), ["call-1", "call-2", "call-3"]);
        assert_eq!(
            assembled.parts.len(),
            4,
            "three results and the note: {:?}",
            assembled.parts
        );
    }

    #[test]
    fn tool_results_ends_the_phase_however_complete_it_is() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_results(vec![result_message("call-1", "first")]);
        assert!(matches!(machine.state(), MachineState::Start));
        assert_eq!(result_ids(machine.pending().last().unwrap()), ["call-1"]);
        assert!(
            matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 1 }),
            "the calls the batch left unanswered are dropped, not carried"
        );

        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_results(vec![Message::user("r")]);
        assert_eq!(
            machine.pending().len(),
            3,
            "a batch with no result is appended as given"
        );
        assert!(matches!(machine.state(), MachineState::Start));
        assert!(
            matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 1 }),
            "and it still ends the phase, as the batch feed always did"
        );

        let mut machine = open_phase(&["call-1", "call-2"]);
        let whole = Message::new(
            Role::User,
            vec![
                MessagePart::tool_result(
                    "call-1",
                    "echo",
                    ToolContent::Text("first".to_string()),
                    false,
                ),
                MessagePart::tool_result(
                    "call-2",
                    "echo",
                    ToolContent::Text("second".to_string()),
                    false,
                ),
            ],
        );
        machine.tool_results(vec![whole]);
        assert_eq!(
            machine.pending().len(),
            3,
            "one message of results follows the request"
        );
        assert_eq!(
            result_ids(machine.pending().last().unwrap()),
            ["call-1", "call-2"]
        );
    }

    #[test]
    fn a_machine_serialized_mid_tool_phase_resumes_with_the_unanswered_calls() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));
        machine.tool_result(result_message("call-2", "second"));

        let snapshot = serde_json::to_value(&machine).expect("serialize");
        let mut restored: LoopMachine =
            serde_json::from_value(snapshot.clone()).expect("deserialize");
        assert_eq!(
            restored.committed_tool_results().count(),
            2,
            "the committed results ride the snapshot"
        );
        let MachineStep::CallTools { calls, .. } = restored.next_step(policy) else {
            panic!("the phase is still open");
        };
        assert_eq!(
            owed_ids(&calls),
            ["call-3"],
            "one call is resumed, not three"
        );

        let mut restored: LoopMachine = serde_json::from_value(snapshot).expect("deserialize");
        restored.tool_result(result_message("call-3", "third"));
        assert_eq!(
            result_ids(restored.pending().last().unwrap()),
            ["call-1", "call-2", "call-3"]
        );

        let pre_field =
            serde_json::to_value(open_phase(&["call-1", "call-2", "call-3"])).expect("serialize");
        assert!(
            pre_field.get("committed_results").is_none(),
            "a phase with no result committed serializes without the field"
        );
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));
        let mut pre_field = serde_json::to_value(&machine).expect("serialize");
        pre_field
            .as_object_mut()
            .expect("machine serializes as a JSON object")
            .remove("committed_results");
        let mut restored: LoopMachine = serde_json::from_value(pre_field)
            .expect("a snapshot written before the field existed deserializes");
        assert_eq!(restored.committed_tool_results().count(), 0);
        let MachineStep::CallTools { calls, .. } = restored.next_step(policy) else {
            panic!("the phase is still open");
        };
        assert_eq!(
            owed_ids(&calls),
            ["call-1", "call-2", "call-3"],
            "every call is owed again — the pre-field semantic"
        );
    }

    #[test]
    fn a_phase_completed_while_parked_keeps_the_park() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));
        assert!(machine.park(), "the machine parks on its tool step");
        assert!(matches!(
            machine.state(),
            MachineState::Paused { prior } if matches!(*prior, MachineState::AwaitingTools { turn: 0 })
        ));

        machine.tool_result(result_message("call-2", "second"));

        assert!(
            matches!(
                machine.state(),
                MachineState::Paused { prior } if matches!(*prior, MachineState::Start)
            ),
            "the park outlives the phase, now holding the step after it: {:?}",
            machine.state()
        );
        assert_eq!(
            result_ids(machine.pending().last().unwrap()),
            ["call-1", "call-2"],
            "the results are assembled all the same"
        );
        assert!(machine.unpark(), "and it resumes");
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { turn: 1 }
        ));
    }

    #[test]
    fn a_new_run_clears_a_tool_phase_left_incomplete() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));

        machine.accept_input("again");
        assert_eq!(machine.committed_tool_results().count(), 0);
        assert!(
            matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 0 }),
            "the owed call is not carried into the new run"
        );
    }

    #[test]
    fn a_terminal_machine_takes_no_tool_result() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.cancel();
        let _ = machine.next_step(policy);
        let before = machine.pending().len();

        machine.tool_result(result_message("call-1", "first"));

        assert_eq!(machine.committed_tool_results().count(), 0);
        assert_eq!(machine.pending().len(), before, "and nothing is appended");
    }

    #[test]
    fn a_batch_over_an_uncommitted_phase_lands_as_given_in_batch_order() {
        let mut machine = open_phase(&["call-1", "call-2"]);

        machine.tool_results(vec![
            result_message("call-1", "first"),
            Message::user("a note"),
            result_message("call-2", "second"),
        ]);

        let shape: Vec<(usize, Vec<String>)> = machine
            .pending()
            .iter()
            .skip(2)
            .map(|message| (message.parts.len(), result_ids(message)))
            .collect();
        assert_eq!(
            shape,
            [
                (1, vec!["call-1".to_string()]),
                (1, Vec::new()),
                (1, vec!["call-2".to_string()]),
            ],
            "one history message per submitted message, in batch order"
        );
        assert_eq!(machine.committed_tool_results().count(), 0);
    }

    #[test]
    fn a_batch_over_committed_results_joins_them_in_call_order() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));

        machine.tool_results(vec![
            result_message("call-3", "third"),
            Message::user("a note"),
            result_message("call-2", "second"),
        ]);

        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "the phase is over and its results have moved on"
        );
        assert_eq!(
            machine.pending().len(),
            4,
            "the prompt, the request, the note as given, the results: {:?}",
            machine.pending()
        );
        assert_eq!(
            result_ids(machine.pending().last().unwrap()),
            ["call-1", "call-2", "call-3"],
            "the saved result and the batch's, in one message in call order"
        );
        assert!(
            matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 1 }),
            "the machine stands ready for the next turn"
        );
    }

    #[test]
    fn an_empty_batch_ends_the_phase_with_the_results_committed() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));

        machine.tool_results(Vec::new());

        assert_eq!(
            result_ids(machine.pending().last().unwrap()),
            ["call-1"],
            "the call the batch left unanswered is dropped, as the batch feed always did"
        );
        assert!(
            matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 1 }),
            "and the phase is over"
        );
    }

    #[test]
    fn an_abandoned_phase_takes_its_committed_results_with_it() {
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));
        machine.fail(LoopError::Cancelled);

        let dropped = machine.salvage_pending();

        assert_eq!(
            dropped.len(),
            1,
            "the unanswered request is the dropped tail"
        );
        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "a result whose request was dropped is committed nowhere"
        );
        let snapshot = serde_json::to_value(&machine).expect("the machine serializes");
        assert!(
            snapshot.get("committed_results").is_none(),
            "and its snapshot carries none: {snapshot}"
        );
    }

    #[test]
    fn a_discarded_buffer_takes_the_phase_s_committed_results_with_it() {
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));

        machine.discard_pending();

        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "the request is gone, and the results committed for its calls with it"
        );
    }

    #[test]
    fn a_phase_whose_request_is_history_keeps_its_committed_results() {
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));
        machine.commit_pending();

        let dropped = machine.salvage_pending();

        assert!(dropped.is_empty(), "nothing is pending to drop");
        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "the request is history, so the phase still has a result to settle"
        );
    }

    #[test]
    fn an_injected_call_reusing_a_phase_call_id_names_no_request() {
        let injected = || {
            Message::new(
                Role::Assistant,
                vec![MessagePart::tool_call(
                    "call-2",
                    "echo",
                    Value::Object(serde_json::Map::new()),
                )],
            )
        };
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));
        machine.commit_pending();
        machine.inject(injected());

        let dropped = machine.salvage_pending();

        assert_eq!(dropped.len(), 1, "the injected call is the incoherent tail");
        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "a call id the phase lists does not make an injected message the request, which is history"
        );

        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));
        machine.commit_pending();
        machine.inject(injected());

        machine.discard_pending();

        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "nor does a discarded buffer holding only that injected call"
        );
    }

    #[test]
    fn a_copy_injected_after_the_request_does_not_hide_it() {
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));
        machine.inject(Message::new(
            Role::Assistant,
            vec![
                MessagePart::tool_call("call-1", "echo", Value::Object(serde_json::Map::new())),
                MessagePart::tool_call("call-2", "echo", Value::Object(serde_json::Map::new())),
            ],
        ));

        let dropped = machine.salvage_pending();

        assert_eq!(
            dropped.len(),
            2,
            "the request and the copy are the dropped tail"
        );
        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "the request left the buffer, copy or no copy"
        );
    }

    #[test]
    fn a_batch_settle_leaves_a_parked_machine_parked_on_start() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2"]);
        assert!(machine.park(), "the machine parks on its tool step");

        machine.tool_results(vec![
            result_message("call-1", "first"),
            result_message("call-2", "second"),
        ]);

        assert!(
            matches!(
                machine.state(),
                MachineState::Paused { prior } if matches!(*prior, MachineState::Start)
            ),
            "the park outlives the batch, now holding the step after it: {:?}",
            machine.state()
        );
        assert!(
            matches!(
                machine.next_step(policy),
                MachineStep::Done(MachineOutcome::Paused { .. })
            ),
            "a parked machine answers Paused, whatever step it holds"
        );
        let landed: Vec<String> = machine
            .pending()
            .iter()
            .skip(2)
            .flat_map(result_ids)
            .collect();
        assert_eq!(
            landed,
            ["call-1", "call-2"],
            "and the batch is appended as given, all the same"
        );
        assert!(machine.unpark(), "a driver un-parks it");
        assert!(
            matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 1 }),
            "only then is the next model step requested"
        );
    }

    #[test]
    fn an_earlier_request_with_the_same_calls_is_not_the_active_one() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_results(vec![
            result_message("call-1", "first"),
            result_message("call-2", "second"),
        ]);
        assert!(
            matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 1 }),
            "the first exchange is settled and the next turn is requested"
        );
        machine.model_response(calls_response(&["call-1", "call-2"]), 0);
        machine.tool_result(result_message("call-1", "again"));
        machine.fail(LoopError::Cancelled);

        let dropped = machine.salvage_pending();

        assert_eq!(
            dropped.len(),
            1,
            "only the second request is the dropped tail"
        );
        assert_eq!(
            machine.history().len(),
            4,
            "the first exchange survives whole: {:?}",
            machine.history()
        );
        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "the active request left, and its result with it"
        );
        let snapshot = serde_json::to_value(&machine).expect("the machine serializes");
        assert!(
            snapshot.get("committed_results").is_none(),
            "and the snapshot carries none: {snapshot}"
        );
    }

    #[test]
    fn an_exact_copy_injected_beside_a_restored_request_names_no_request() {
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));
        machine.commit_pending();
        machine.inject(Message::new(
            Role::Assistant,
            vec![
                MessagePart::tool_call("call-1", "echo", Value::Object(serde_json::Map::new())),
                MessagePart::tool_call("call-2", "echo", Value::Object(serde_json::Map::new())),
            ],
        ));

        let dropped = machine.salvage_pending();

        assert_eq!(dropped.len(), 1, "the copy is the incoherent tail");
        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "the request is history; a copy of it in the buffer is no request"
        );
    }

    /// Every ordering of `0..n`.
    fn orders_of(n: usize) -> Vec<Vec<usize>> {
        fn permute(items: &mut Vec<usize>, from: usize, out: &mut Vec<Vec<usize>>) {
            if from == items.len() {
                out.push(items.clone());
                return;
            }
            for swap in from..items.len() {
                items.swap(from, swap);
                permute(items, from.saturating_add(1), out);
                items.swap(from, swap);
            }
        }
        let mut items: Vec<usize> = (0..n).collect();
        let mut out = Vec::new();
        permute(&mut items, 0, &mut out);
        out
    }

    /// The phase positions a listed batch of calls reports.
    fn positions_of(calls: &[PendingToolCall]) -> Vec<usize> {
        calls.iter().map(PendingToolCall::position).collect()
    }

    #[test]
    fn every_commit_order_completes_the_phase_on_its_last_result() {
        let policy = test_policy(5);
        let ids = ["c0", "c1", "c2", "c3"];
        let orders = orders_of(ids.len());
        assert_eq!(orders.len(), 24, "every permutation is driven");
        for by_position in [false, true] {
            for order in &orders {
                let mut machine = open_phase(&ids);
                let mut still_owed: Vec<&str> = ids.to_vec();
                for (committed, position) in order.iter().enumerate() {
                    let result = result_message(ids[*position], "a result");
                    if by_position {
                        machine.tool_result_at(*position, result);
                    } else {
                        machine.tool_result(result);
                    }
                    still_owed.retain(|id| *id != ids[*position]);
                    let last = committed == order.len().saturating_sub(1);
                    assert_eq!(
                        matches!(machine.state(), MachineState::Start),
                        last,
                        "by position {by_position}, order {order:?}: the phase is complete only on the last result"
                    );
                    if !last {
                        let MachineStep::CallTools { calls, .. } = machine.next_step(policy) else {
                            panic!(
                                "by position {by_position}, order {order:?}: the phase stays open"
                            );
                        };
                        assert_eq!(
                            owed_ids(&calls),
                            still_owed,
                            "by position {by_position}, order {order:?}: exactly the unanswered calls are listed"
                        );
                    }
                }
                let assembled = machine.pending().last().unwrap();
                assert_eq!(
                    result_ids(assembled),
                    ids,
                    "by position {by_position}, order {order:?}: the results reach the history in call order"
                );
                assert_eq!(machine.committed_tool_results().count(), 0);
            }
        }
    }

    #[test]
    fn an_abandoned_phase_ows_its_calls_again_and_completes_afresh() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));

        let dropped = machine.salvage_pending();

        assert_eq!(dropped.len(), 1, "the request goes and the calls stay");
        let MachineStep::CallTools { calls, .. } = machine.next_step(policy) else {
            panic!("the phase stays open on a machine that has not ended");
        };
        assert_eq!(
            owed_ids(&calls),
            ["call-1", "call-2", "call-3"],
            "every call is owed again"
        );

        machine.tool_result(result_message("call-2", "second"));
        machine.tool_result(result_message("call-3", "third"));
        assert!(
            matches!(machine.state(), MachineState::AwaitingTools { turn: 0 }),
            "one call is still owed: the phase does not complete early"
        );
        machine.tool_result(result_message("call-1", "first again"));
        assert!(matches!(machine.state(), MachineState::Start));
        assert_eq!(
            result_ids(machine.pending().last().unwrap()),
            ["call-1", "call-2", "call-3"]
        );
    }

    #[test]
    fn a_request_s_place_rides_the_snapshot() {
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_results(vec![
            result_message("call-1", "first"),
            result_message("call-2", "second"),
        ]);
        let _ = machine.next_step(test_policy(5));
        machine.model_response(calls_response(&["call-1", "call-2"]), 0);
        machine.tool_result(result_message("call-1", "again"));
        let snapshot = serde_json::to_value(&machine).expect("serialize");

        let mut restored: LoopMachine = serde_json::from_value(snapshot).expect("deserialize");
        restored.fail(LoopError::Cancelled);
        let dropped = restored.salvage_pending();

        assert_eq!(dropped.len(), 1, "the second request is the dropped tail");
        assert_eq!(
            restored.committed_tool_results().count(),
            0,
            "a restored machine knows which request is the active one"
        );
    }

    #[test]
    fn a_result_committed_by_position_lands_there_whatever_id_it_carries() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2"]);

        machine.tool_result_at(1, result_message("call-1", "filed by place"));

        let MachineStep::CallTools { calls, .. } = machine.next_step(policy) else {
            panic!("the first call is still owed");
        };
        assert_eq!(
            owed_ids(&calls),
            ["call-1"],
            "the commit took the second call's place, not the first call carrying that id"
        );

        machine.tool_result_at(0, result_message("call-1", "first"));
        let texts: Vec<String> = machine
            .pending()
            .last()
            .unwrap()
            .parts
            .iter()
            .filter_map(|part| match part {
                MessagePart::ToolResult {
                    output: ToolContent::Text(text),
                    ..
                } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            texts,
            ["first", "filed by place"],
            "each where its position put it"
        );
    }

    #[test]
    fn a_position_without_an_owed_call_appends_the_message_as_given() {
        let mut machine = open_phase(&["call-1", "call-2"]);

        machine.tool_result_at(2, result_message("call-9", "past the phase"));
        machine.tool_result_at(0, result_message("call-1", "first"));
        machine.tool_result_at(0, Message::user("for a call already answered"));

        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "only the commit on an owed call took"
        );
        let appended: Vec<Vec<String>> = machine.pending().iter().skip(2).map(result_ids).collect();
        assert_eq!(
            appended,
            [vec!["call-9".to_string()], Vec::new()],
            "the other two are appended as given, in order"
        );
        assert!(
            matches!(machine.state(), MachineState::AwaitingTools { turn: 0 }),
            "and the second call stays owed"
        );
    }

    #[test]
    fn a_positional_commit_on_a_snapshot_without_slots_opens_them() {
        let mut snapshot =
            serde_json::to_value(open_phase(&["call-1", "call-2"])).expect("serialize");
        snapshot
            .as_object_mut()
            .expect("a machine serializes as an object")
            .remove("committed_results");
        let mut restored: LoopMachine = serde_json::from_value(snapshot)
            .expect("a snapshot written before the slots deserializes");

        restored.tool_result_at(1, result_message("call-2", "second"));

        assert_eq!(restored.committed_tool_results().count(), 1);
        assert!(
            matches!(restored.state(), MachineState::AwaitingTools { turn: 0 }),
            "one call is still owed"
        );
        restored.tool_result_at(0, result_message("call-1", "first"));
        assert_eq!(
            result_ids(restored.pending().last().unwrap()),
            ["call-1", "call-2"]
        );
    }

    #[test]
    fn restored_calls_report_their_places_in_the_phase() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));
        let snapshot = serde_json::to_value(&machine).expect("serialize");

        let mut restored: LoopMachine = serde_json::from_value(snapshot).expect("deserialize");
        let MachineStep::CallTools { calls, .. } = restored.next_step(policy) else {
            panic!("the phase is still open");
        };
        assert_eq!(owed_ids(&calls), ["call-2", "call-3"]);
        assert_eq!(
            positions_of(&calls),
            [1, 2],
            "numbered by the phase's calls, not by the calls still owed"
        );

        restored.tool_result_at(2, result_message("call-3", "third"));
        restored.tool_result_at(1, result_message("call-2", "second"));
        assert_eq!(
            result_ids(restored.pending().last().unwrap()),
            ["call-1", "call-2", "call-3"],
            "committed out of order, assembled in call order"
        );
    }

    #[test]
    fn a_rewrite_that_keeps_the_request_keeps_the_phase() {
        let policy = test_policy(5);
        let mut machine = LoopMachine::from_history(vec![
            Message::user("an old question"),
            Message::assistant("an old answer"),
        ]);
        machine.accept_input("work");
        let _ = machine.next_step(policy);
        let request = calls_response(&["call-1", "call-2"]).message;
        machine.model_response(calls_response(&["call-1", "call-2"]), 0);
        machine.tool_result(result_message("call-1", "first"));

        // The two older messages are pruned away and what is left committed.
        machine.adopt_pruned(vec![Message::user("work"), request], 2);
        machine.discard_pending();

        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "the request survived the rewrite, so the result committed for its call stays"
        );
        machine.tool_result(result_message("call-2", "second"));
        assert_eq!(
            result_ids(machine.pending().last().unwrap()),
            ["call-1", "call-2"],
            "and the phase completes on the remaining result"
        );
        assert!(
            matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 1 }),
            "ready for the next turn over the rewritten conversation"
        );
    }

    #[test]
    fn a_rewrite_that_moves_no_boundary_needs_no_remap() {
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));

        machine.adopt_pruned(machine.full_history(), 0);
        machine.discard_pending();

        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "the request still sits where it was recorded, in the discarded buffer"
        );
    }

    /// A machine whose second turn requested the very same calls as its
    /// first, with a result committed for the active request.
    fn machine_with_a_twin_of_the_request() -> LoopMachine {
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_results(vec![
            result_message("call-1", "first"),
            result_message("call-2", "second"),
        ]);
        let _ = machine.next_step(test_policy(5));
        machine.model_response(calls_response(&["call-1", "call-2"]), 0);
        machine.tool_result(result_message("call-1", "again"));
        machine
    }

    #[test]
    fn a_rewrite_that_leaves_the_request_in_doubt_is_not_adopted() {
        let mut machine = machine_with_a_twin_of_the_request();
        let before = machine.full_history();

        // Both requests, identical in content, survive the rewrite.
        machine.adopt_pruned(before.iter().skip(1).cloned().collect(), 0);

        assert_eq!(
            machine.full_history().len(),
            before.len(),
            "which survivor is the request cannot be told, so the conversation stays as it was"
        );
        assert!(
            matches!(machine.state(), MachineState::AwaitingTools { turn: 1 }),
            "and the phase stays open on its request: {:?}",
            machine.state()
        );

        let dropped = machine.salvage_pending();

        assert_eq!(dropped.len(), 1, "the active request is the dropped tail");
        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "its result goes with it, found by the place recorded before the rewrite"
        );
    }

    #[test]
    fn a_rewrite_that_keeps_only_a_twin_is_not_adopted() {
        let mut machine = machine_with_a_twin_of_the_request();
        machine.commit_pending();
        let before = machine.full_history();

        // The rewrite drops the active request and keeps its earlier twin.
        machine.adopt_pruned(before.iter().take(4).cloned().collect(), 4);

        assert_eq!(
            machine.full_history().len(),
            before.len(),
            "the lone survivor may be the twin, so the conversation stays as it was"
        );
        machine.discard_pending();
        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "the request is still in the history, so its result stays with it"
        );
        machine.tool_result(result_message("call-2", "second again"));
        assert_eq!(
            result_ids(machine.pending().last().unwrap()),
            ["call-1", "call-2"],
            "and the phase completes as if nothing had been rewritten"
        );
    }

    #[test]
    fn a_rewrite_that_drops_the_request_retires_its_phase() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));

        machine.adopt_pruned(vec![Message::user("work")], 1);

        assert_eq!(
            machine.committed_tool_results().count(),
            0,
            "no result outlives the request it was committed beside"
        );
        assert!(
            matches!(machine.state(), MachineState::Start),
            "and no phase remains open: {:?}",
            machine.state()
        );
        assert!(
            matches!(machine.next_step(policy), MachineStep::CallLLM { turn: 1 }),
            "the machine stands where an ended phase leaves it"
        );
    }

    #[test]
    fn a_listed_step_keeps_its_places_through_serde() {
        let policy = test_policy(5);
        let mut machine = open_phase(&["call-1", "call-2", "call-3"]);
        machine.tool_result(result_message("call-1", "first"));
        let MachineStep::CallTools { calls, .. } = machine.next_step(policy) else {
            panic!("two calls are still owed");
        };
        let before = positions_of(&calls);
        let step = MachineStep::CallTools { turn: 0, calls };

        let travelled: MachineStep =
            serde_json::from_value(serde_json::to_value(&step).expect("serialize"))
                .expect("a step deserializes as it serialized");

        let MachineStep::CallTools { calls, .. } = travelled else {
            panic!("the step round-trips as the same step");
        };
        assert_eq!(
            positions_of(&calls),
            before,
            "each call keeps its place in the phase"
        );
        assert_eq!(before, [1, 2]);
    }

    /// A machine holding an open phase whose recorded request place was
    /// dropped from its snapshot, as one written before the field reads.
    fn machine_without_a_recorded_request(machine: &LoopMachine) -> LoopMachine {
        let mut snapshot = serde_json::to_value(machine).expect("serialize");
        snapshot
            .as_object_mut()
            .expect("a machine serializes as an object")
            .remove("request_at");
        serde_json::from_value(snapshot).expect("a snapshot without the place deserializes")
    }

    #[test]
    fn a_rewrite_that_edits_the_request_keeps_the_phase_and_is_refused() {
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));
        let mut edited = calls_response(&["call-1", "call-2"]).message;
        edited
            .parts
            .insert(0, MessagePart::text("edited since the run opened"));

        machine.adopt_pruned(vec![edited], 1);

        assert_eq!(
            machine.full_history().len(),
            2,
            "the request was edited, not removed, so the rewrite is refused and the conversation stands"
        );
        assert_eq!(
            machine.pending().len(),
            2,
            "nothing of the rewrite was installed"
        );
        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "and the result committed beside the request stays with it"
        );
        assert!(
            matches!(machine.state(), MachineState::AwaitingTools { turn: 0 }),
            "the phase stays open on its request: {:?}",
            machine.state()
        );
    }

    #[test]
    fn an_equal_length_rewrite_that_moves_the_request_follows_it() {
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));

        // The same two messages, the request first now, and committed.
        machine.adopt_pruned(
            vec![
                calls_response(&["call-1", "call-2"]).message,
                Message::user("work"),
            ],
            1,
        );

        machine.discard_pending();
        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "the request sits in the history: its place moved with it, so nothing was abandoned"
        );
        assert_eq!(machine.history().len(), 1);
    }

    #[test]
    fn a_restored_phase_without_a_recorded_request_is_placed_by_its_calls() {
        let mut machine = open_phase(&["call-1", "call-2"]);
        machine.tool_result(result_message("call-1", "first"));
        machine.commit_pending();
        let mut restored = machine_without_a_recorded_request(&machine);

        // The rewrite drops the prompt and keeps the request.
        restored.adopt_pruned(vec![calls_response(&["call-1", "call-2"]).message], 1);

        assert_eq!(
            restored.full_history().len(),
            1,
            "one message carries the phase's calls, so the request is placed and the rewrite adopted"
        );
        restored.discard_pending();
        assert_eq!(
            restored.committed_tool_results().count(),
            1,
            "the request is in the history, so its result stays"
        );
        restored.adopt_pruned(vec![Message::user("work")], 1);
        assert_eq!(
            restored.committed_tool_results().count(),
            0,
            "placed by its calls, the request is followed from then on"
        );
    }

    #[test]
    fn a_restored_phase_whose_request_cannot_be_placed_refuses_the_rewrite() {
        let mut machine = machine_with_a_twin_of_the_request();
        machine.commit_pending();
        let mut restored = machine_without_a_recorded_request(&machine);
        let before = restored.full_history();

        // Both requests carry the phase's calls; neither can be named the request.
        restored.adopt_pruned(before.iter().skip(1).cloned().collect(), 0);

        assert_eq!(
            restored.full_history().len(),
            before.len(),
            "which message is the request cannot be told, so the rewrite is refused"
        );
        assert_eq!(
            restored.committed_tool_results().count(),
            1,
            "and the result committed beside the request stays"
        );
    }

    #[test]
    fn a_rewrite_that_edits_both_twins_keeps_the_phase_and_is_refused() {
        let mut machine = machine_with_a_twin_of_the_request();
        let before = machine.full_history();

        // The prompt is dropped, and both requests — which carry the phase's
        // calls — are edited, so neither equals the active one any more.
        let rewritten: Vec<Message> = before
            .iter()
            .skip(1)
            .cloned()
            .map(|mut message| {
                if !message.tool_call_parts().is_empty() {
                    message
                        .parts
                        .insert(0, MessagePart::text("edited since the run opened"));
                }
                message
            })
            .collect();
        machine.adopt_pruned(rewritten, 0);

        assert_eq!(
            machine.full_history().len(),
            before.len(),
            "the calls are still in the conversation, so the phase is neither retired nor its request followed: the rewrite is refused"
        );
        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "and the result committed beside the request stays"
        );
        assert!(
            matches!(machine.state(), MachineState::AwaitingTools { turn: 1 }),
            "the phase stays open: {:?}",
            machine.state()
        );
    }

    #[test]
    fn try_adopt_pruned_reports_whether_the_rewrite_was_installed() {
        let mut machine = machine_with_a_twin_of_the_request();
        let before = machine.full_history();
        assert!(
            machine.try_adopt_pruned(before.clone(), 0),
            "the conversation handed back unchanged is adopted: the request is where it was"
        );
        assert!(
            !machine.try_adopt_pruned(before.iter().skip(1).cloned().collect(), 0),
            "a rewrite that leaves the request in doubt is refused"
        );
        assert_eq!(
            machine.full_history().len(),
            before.len(),
            "and installs nothing"
        );

        let mut machine = open_phase(&["call-1", "call-2"]);
        assert!(
            machine.try_adopt_pruned(machine.full_history(), 0),
            "an untouched rewrite is adopted"
        );
        machine.fail(LoopError::Cancelled);
        assert!(
            !machine.try_adopt_pruned(vec![Message::user("late")], 0),
            "a terminal machine installs nothing"
        );
    }

    #[test]
    fn awaiting_tools_carries_its_turn_alone() {
        let mut machine = small_machine();
        machine.accept_input("go");
        let _ = machine.next_step(test_policy(3));
        machine.model_response(tool_response("echo", &["echo"], 10), 0);

        let MachineState::AwaitingTools { turn } = machine.state() else {
            panic!("the machine awaits its tool results");
        };
        assert_eq!(
            turn, 0,
            "the variant is still pattern-matched on its turn alone"
        );
    }

    #[test]
    fn a_coherent_pending_salvages_everything() {
        let mut machine = small_machine();
        machine.accept_input("task");
        machine.model_response(tool_response("echo", &["echo"], 10), 0);
        feed_tool_result(&mut machine, "call_1", "echo");
        let dropped = machine.salvage_pending();
        assert!(
            dropped.is_empty(),
            "a coherent buffer (a cancel mid-model-call shape) drops nothing, got {dropped:?}"
        );
        assert_eq!(
            machine.history().len(),
            4,
            "seed + prompt + the completed tool exchange are committed"
        );
        assert_eq!(
            machine.full_history().len(),
            4,
            "the pending buffer is empty after salvage"
        );
    }

    #[test]
    fn an_unanswered_trailing_tool_call_is_dropped() {
        let mut machine = small_machine();
        machine.accept_input("task");
        machine.model_response(tool_response("echo", &["echo"], 10), 0);
        feed_tool_result(&mut machine, "call_1", "echo");
        machine.model_response(tool_response_with_id("call_2", "slow"), 0);
        let dropped = machine.salvage_pending();
        assert_eq!(
            dropped.len(),
            1,
            "only the unanswered assistant turn is the dropped tail, got {dropped:?}"
        );
        assert_eq!(
            tool_call_parts_of(&dropped[0]),
            vec!["call_2".to_string()],
            "the dropped message is the mid-dispatch tool-call turn"
        );
        assert_eq!(
            machine.history().len(),
            4,
            "seed + prompt + the completed first exchange are committed"
        );
    }

    #[test]
    fn an_unanswered_first_assistant_turn_keeps_only_the_prompt() {
        let mut machine = small_machine();
        machine.accept_input("task");
        machine.model_response(tool_response("echo", &["echo"], 10), 0);
        let dropped = machine.salvage_pending();
        assert_eq!(
            dropped.len(),
            1,
            "the first, never-dispatched assistant turn is the dropped tail"
        );
        assert_eq!(
            machine.history().len(),
            2,
            "only the seed and the prompt survive"
        );
    }

    #[test]
    fn a_text_only_trailing_assistant_message_is_coherent() {
        let mut machine = small_machine();
        machine.accept_input("task");
        machine.model_response(tool_response("echo", &["echo"], 10), 0);
        feed_tool_result(&mut machine, "call_1", "echo");
        machine.model_response(text_response("done", 10, 5), 0);
        let dropped = machine.salvage_pending();
        assert!(
            dropped.is_empty(),
            "a text-only assistant message opens no tool calls, so nothing is dropped"
        );
        assert_eq!(
            machine.history().len(),
            5,
            "seed + prompt + tool exchange + the final text turn are committed"
        );
    }

    #[test]
    fn an_empty_pending_salvages_nothing() {
        let mut machine = LoopMachine::from_history(Vec::new());
        let dropped = machine.salvage_pending();
        assert!(dropped.is_empty(), "an empty buffer has nothing to drop");
        assert!(
            machine.history().is_empty(),
            "an empty buffer commits nothing"
        );
    }

    /// A tool-call response that opens with a reasoning trace.
    ///
    /// The streaming accumulator's shape for a reasoning model turn:
    /// the thinking part arrives ahead of the tool call it reasons
    /// toward, and both ride one assistant message.
    fn thinking_tool_response(trace: &str, call_id: &str, tool: &str) -> ModelResponse {
        let parts = vec![
            MessagePart::Thinking {
                text: trace.to_string(),
                signature: None,
                redacted: None,
            },
            MessagePart::tool_call(call_id, tool, Value::Object(serde_json::Map::new())),
        ];
        ModelResponse {
            message: Message::new(Role::Assistant, parts),
            input_tokens: 10,
            output_tokens: 10,
            stop_reason: StopReason::ToolCall,
            available_tools: vec![tool.to_string()],
        }
    }

    /// A terminal response that opens with a reasoning trace.
    ///
    /// The final-answer sibling of [`thinking_tool_response`]: the
    /// trace ahead of the visible text, on the newest assistant
    /// message.
    fn thinking_text_response(trace: &str, text: &str) -> ModelResponse {
        let parts = vec![
            MessagePart::Thinking {
                text: trace.to_string(),
                signature: None,
                redacted: None,
            },
            MessagePart::text(text),
        ];
        ModelResponse {
            message: Message::new(Role::Assistant, parts),
            input_tokens: 10,
            output_tokens: 10,
            stop_reason: StopReason::EndTurn,
            available_tools: Vec::new(),
        }
    }

    /// The reasoning traces a slice of messages still carries.
    ///
    /// Collects every thinking part's text, in message order, so
    /// boundary pins can name exactly which traces survived.
    fn thinking_texts_of(messages: &[Message]) -> Vec<String> {
        messages
            .iter()
            .flat_map(|message| &message.parts)
            .filter_map(|part| match part {
                MessagePart::Thinking { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn session_retention_keeps_prior_turn_thinking_at_the_boundary() {
        let mut machine = small_machine();
        machine.accept_input("task");
        machine.model_response(thinking_tool_response("first pass", "call_1", "echo"), 0);
        feed_tool_result(&mut machine, "call_1", "echo");
        machine.model_response(thinking_text_response("final pass", "done"), 0);
        machine.commit_pending();
        assert_eq!(
            thinking_texts_of(machine.history()),
            vec!["first pass".to_string(), "final pass".to_string()],
            "under session retention every turn's reasoning rides the committed history — the \
             request prefix stays byte-stable across the boundary"
        );
    }

    #[test]
    fn live_turn_thinking_survives_its_own_tool_loop() {
        let mut machine = small_machine();
        machine.accept_input("task");
        machine.model_response(thinking_tool_response("live trace", "call_1", "echo"), 0);
        assert_eq!(
            thinking_texts_of(&machine.full_history()),
            vec!["live trace".to_string()],
            "the live turn's reasoning stays replayable beside its tool call"
        );
        feed_tool_result(&mut machine, "call_1", "echo");
        assert_eq!(
            thinking_texts_of(&machine.full_history()),
            vec!["live trace".to_string()],
            "the request that carries the tool results still finds the thinking block beside \
             the tool call — the interleaved-thinking contract holds within the turn"
        );
    }

    #[test]
    fn session_retention_keeps_a_resumed_history_s_reasoning() {
        let seeded = vec![
            Message::user("earlier question"),
            Message::new(
                Role::Assistant,
                vec![
                    MessagePart::Thinking {
                        text: "reasoning from a finished run".to_string(),
                        signature: None,
                        redacted: None,
                    },
                    MessagePart::text("earlier answer"),
                ],
            ),
        ];
        let mut machine = LoopMachine::from_history(seeded);
        machine.accept_input("new question");
        assert_eq!(
            thinking_texts_of(&machine.full_history()),
            vec!["reasoning from a finished run".to_string()],
            "under session retention a resumed history's reasoning rides the new run verbatim — \
             the prefix the previous process built stays cacheable"
        );
    }

    #[test]
    fn session_retention_keeps_a_reasoning_only_assistant_message() {
        let reasoning_only = Message::new(
            Role::Assistant,
            vec![MessagePart::Thinking {
                text: "reasoning with no visible answer".to_string(),
                signature: None,
                redacted: None,
            }],
        );
        let mut machine = LoopMachine::from_history(vec![Message::user("q1"), reasoning_only]);
        machine.accept_input("q2");
        assert_eq!(
            machine.full_history().len(),
            3,
            "under session retention the reasoning-only message rides untouched beside the \
             prompts — dropping it would rewrite the prefix the mode exists to keep stable"
        );
    }

    fn tool_call_parts_of(message: &Message) -> Vec<String> {
        message
            .tool_call_parts()
            .into_iter()
            .map(|(id, _, _)| id.to_string())
            .collect()
    }

    /// A string long enough to exceed the compaction threshold in tests that
    /// use `context_window: 100, compact_threshold: 50` (trigger at 50 tokens
    /// = 200 chars). The machine estimates tokens from message text now, not
    /// from the provider's `input_tokens` field.
    fn long_text(n: usize) -> String {
        "x".repeat(n)
    }

    fn count_tokens(machine: &LoopMachine) -> u64 {
        use crate::compact::TokenCounter;
        crate::compact::HeuristicTokenCounter.count(&machine.full_history())
    }

    fn count_vec_tokens(messages: &[Message]) -> u64 {
        crate::compact::CompactionOutcome::estimate_tokens(messages)
    }

    fn same_step(a: &MachineStep, b: &MachineStep) -> bool {
        serde_json::to_string(a).unwrap_or_default() == serde_json::to_string(b).unwrap_or_default()
    }

    #[test]
    fn calling_llm_from_new_emits_call_llm_step() {
        let mut machine = LoopMachine::from_history(vec![Message::user("hello")]);
        let step = machine.next_step(test_policy(5));
        let MachineStep::CallLLM { turn } = step else {
            panic!("expected CallLLM, got {step:?}");
        };
        assert_eq!(turn, 0);
        assert_eq!(machine.state(), MachineState::AwaitingModel { turn: 0 });
    }

    #[test]
    fn turn_starts_records_full_history_length_when_the_turn_is_requested() {
        let policy = test_policy(5);
        let mut machine =
            LoopMachine::from_history(vec![Message::user("earlier"), Message::assistant("kept")]);
        machine.accept_input("work");
        let mut observed = Vec::new();
        for turn in 0..3 {
            assert!(
                matches!(machine.next_step(policy), MachineStep::CallLLM { turn: requested } if requested == turn),
                "turn {turn} is the one requested"
            );
            observed.push(machine.full_history().len());
            if turn == 0 {
                // A second poll of the same step is the same request: it
                // records nothing twice.
                assert!(matches!(
                    machine.next_step(policy),
                    MachineStep::CallLLM { turn: 0 }
                ));
            }
            if turn < 2 {
                machine.model_response(tool_response("echo", &["echo"], 0), 0);
                assert!(matches!(
                    machine.next_step(policy),
                    MachineStep::CallTools { .. }
                ));
                feed_tool_result(&mut machine, "call_1", "echo");
            } else {
                machine.model_response(text_response("done", 0, 0), 0);
            }
        }
        assert_eq!(
            observed,
            [3, 5, 7],
            "each turn is requested on the whole conversation so far, its input included"
        );
        assert_eq!(
            machine.turn_starts(),
            &[Some(3), Some(5), Some(7)],
            "one start per requested turn, in turn order, each the length observed at the request"
        );
        assert_eq!(machine.history_len_at_turn(1), Some(5));
        assert_eq!(
            machine.history_len_at_turn(3),
            None,
            "no fourth turn was requested"
        );
    }

    #[test]
    fn a_turn_requested_again_keeps_the_start_of_its_first_request() {
        let policy = test_policy(5);
        let mut machine = LoopMachine::from_history(Vec::new());
        machine.accept_input("work");
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { turn: 0 }
        ));
        assert_eq!(machine.turn_starts(), &[Some(1)]);
        // A message joins the conversation before the turn is re-requested.
        machine.inject(Message::user("a steering note"));
        assert_eq!(machine.full_history().len(), 2);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { turn: 0 }
        ));
        assert_eq!(
            machine.turn_starts(),
            &[Some(1)],
            "the turn keeps the start of its first request, not of the later one"
        );
    }

    #[test]
    fn turn_starts_survive_a_rewind_without_duplicates() {
        let policy = test_policy(5);
        let mut machine = LoopMachine::from_history(Vec::new());
        machine.accept_input("first");
        for turn in 0..3 {
            assert!(
                matches!(machine.next_step(policy), MachineStep::CallLLM { turn: requested } if requested == turn),
                "turn {turn} is the one requested"
            );
            machine.model_response(text_response("answer", 0, 0), 0);
            if turn < 2 {
                machine.accept_followup("next");
            }
        }
        assert_eq!(
            machine.turn_starts(),
            &[Some(1), Some(3), Some(5)],
            "a follow-up turn continues the run's numbering, so the run's three turns are recorded in order"
        );
        machine.commit_pending();
        assert_eq!(machine.history().len(), 6);

        // The host takes back the last two turns: rewind to where turn 1
        // was requested.
        let cut = machine
            .history_len_at_turn(1)
            .expect("turn 1 was requested");
        assert_eq!(cut, 3);
        assert_eq!(machine.rewind_to(cut).expect("the machine rests"), 3);
        assert_eq!(
            machine.turn_starts(),
            &[Some(1), Some(3), None],
            "turn 2's start addressed dropped messages and is evicted; turn 1's is the cut itself, and stays"
        );

        // A run started there numbers its turns from zero again and
        // records its own first start once.
        machine.accept_input("second");
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { turn: 0 }
        ));
        assert_eq!(
            machine.turn_starts(),
            &[Some(4)],
            "the new run's turn 0 starts on the three kept messages and its own prompt"
        );
    }

    #[test]
    fn a_compaction_evicts_the_turn_starts_recorded_before_it() {
        let policy = test_policy(5);
        let mut machine = LoopMachine::from_history(Vec::new());
        machine.accept_input("work");
        let _ = machine.next_step(policy);
        machine.model_response(tool_response("echo", &["echo"], 0), 0);
        let _ = machine.next_step(policy);
        feed_tool_result(&mut machine, "call_1", "echo");
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { turn: 1 }
        ));
        assert_eq!(machine.turn_starts(), &[Some(1), Some(3)]);

        // Mid-run, the compacted conversation replaces the history whole.
        assert!(
            machine.compaction_result(vec![Message::user("a summary of the work")], 900, 100),
            "the pass is adopted"
        );
        assert!(
            machine.turn_starts().is_empty(),
            "no recorded start addresses the conversation that was just replaced"
        );
        assert_eq!(machine.history_len_at_turn(0), None);

        // The turn the pass interrupted is requested again, on the
        // compacted conversation.
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { turn: 1 }
        ));
        assert_eq!(
            machine.turn_starts(),
            &[None, Some(1)],
            "the turn requested after the compaction records its start against it; the earlier turn stays evicted"
        );

        // At rest, the host's manual pass is the same kind of rewrite.
        machine.cancel();
        let _ = machine.next_step(policy);
        machine
            .install_manual_compaction(vec![Message::user("a shorter telling")], 1, 5)
            .expect("a resting machine installs the compacted feed");
        assert!(
            machine.turn_starts().is_empty(),
            "a manual pass clears the record like every wholesale rewrite"
        );
    }

    #[test]
    fn a_rewrite_of_the_same_length_keeps_the_turn_starts() {
        let policy = test_policy(5);
        let mut machine = LoopMachine::from_history(Vec::new());
        machine.accept_input("work");
        let _ = machine.next_step(policy);
        machine.model_response(tool_response("echo", &["echo"], 0), 0);
        let _ = machine.next_step(policy);
        feed_tool_result(&mut machine, "call_1", "echo");
        let _ = machine.next_step(policy);
        assert_eq!(machine.turn_starts(), &[Some(1), Some(3)]);

        // Any rewrite of the same length: the same messages at the same
        // boundaries.
        let mut reclaimed = machine.full_history();
        *reclaimed.last_mut().expect("the conversation is not empty") =
            Message::user("[reclaimed]");
        machine.adopt_pruned(reclaimed, machine.history().len());
        assert_eq!(
            machine.turn_starts(),
            &[Some(1), Some(3)],
            "unmoved boundaries keep their addresses"
        );

        // A rewrite of another length is not that pass.
        machine.adopt_pruned(vec![Message::user("a different conversation")], 0);
        assert!(
            machine.turn_starts().is_empty(),
            "starts measured against a conversation of another length address nothing"
        );
    }

    #[test]
    fn a_salvage_keeps_the_starts_that_still_address_committed_turns() {
        let policy = test_policy(5);
        let mut machine = LoopMachine::from_history(Vec::new());
        machine.accept_input("work");
        let _ = machine.next_step(policy);
        machine.model_response(tool_response("echo", &["echo"], 0), 0);
        let _ = machine.next_step(policy);
        machine.inject(Message::user("a steering note"));
        feed_tool_result(&mut machine, "call_1", "echo");
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { turn: 1 }
        ));
        assert_eq!(machine.turn_starts(), &[Some(1), Some(4)]);
        // The run is interrupted with turn 1's call unanswered.
        machine.model_response(tool_response("echo", &["echo"], 0), 0);

        let dropped = machine.salvage_pending();
        assert_eq!(dropped.len(), 1, "only the unanswered call is dropped");
        assert_eq!(machine.history().len(), 4);
        assert_eq!(
            machine.turn_starts(),
            &[Some(1), Some(4)],
            "a start at the committed length is the cut itself: the history is exactly what turn 1 was requested on"
        );
    }

    #[test]
    fn a_salvage_evicts_a_start_that_addressed_the_dropped_tail() {
        let policy = test_policy(5);
        let mut machine = LoopMachine::from_history(Vec::new());
        // A driver that staged an unanswered call before asking for a turn.
        machine.inject(Message::new(
            Role::Assistant,
            vec![MessagePart::tool_call(
                "call_x",
                "echo",
                serde_json::json!({}),
            )],
        ));
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { turn: 0 }
        ));
        assert_eq!(
            machine.turn_starts(),
            &[Some(1)],
            "turn 0 is requested behind the staged call"
        );
        machine.model_response(text_response("done", 0, 0), 0);

        let dropped = machine.salvage_pending();
        assert_eq!(
            dropped.len(),
            2,
            "the open call takes everything after it with it"
        );
        assert!(machine.history().is_empty());
        assert_eq!(
            machine.turn_starts(),
            &[None],
            "the start addressed a message the salvage dropped"
        );
        assert_eq!(machine.history_len_at_turn(0), None);
    }

    #[test]
    fn a_discard_evicts_the_starts_that_addressed_the_discarded_buffer() {
        let policy = test_policy(5);
        let mut machine = LoopMachine::from_history(Vec::new());
        machine.accept_input("work");
        let _ = machine.next_step(policy);
        assert_eq!(machine.turn_starts(), &[Some(1)]);

        machine.discard_pending();
        assert_eq!(
            machine.turn_starts(),
            &[None],
            "the start addressed a buffer that is gone"
        );
        assert_eq!(machine.history_len_at_turn(0), None);
    }

    #[test]
    fn old_snapshots_without_turn_starts_deserialize() {
        let mut machine = LoopMachine::from_history(Vec::new());
        let fresh = serde_json::to_value(&machine).expect("serialize");
        assert!(
            fresh
                .as_object()
                .expect("machine serializes as a JSON object")
                .get("turn_starts")
                .is_none(),
            "a machine that has recorded nothing serializes without the field"
        );
        machine.accept_input("work");
        let _ = machine.next_step(test_policy(5));

        let snapshot = serde_json::to_value(&machine).expect("serialize");
        let again: LoopMachine = serde_json::from_value(snapshot.clone()).expect("deserialize");
        assert_eq!(
            again.turn_starts(),
            &[Some(1)],
            "a recorded start rides the snapshot"
        );

        let mut pre_field = snapshot;
        pre_field
            .as_object_mut()
            .expect("machine serializes as a JSON object")
            .remove("turn_starts");
        let restored: LoopMachine = serde_json::from_value(pre_field)
            .expect("a snapshot written before the field existed deserializes");
        assert!(
            restored.turn_starts().is_empty(),
            "with no recorded start — the pre-field semantic"
        );
        assert_eq!(restored.history_len_at_turn(0), None);
    }

    #[test]
    fn machine_api_has_no_async_no_tokio_no_apiclient() {
        let mut machine = LoopMachine::from_history(vec![Message::user("hello")]);
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::CallLLM { .. }
        ));
        machine.model_response(text_response("hi", 5, 3), 0);
        // A text-only turn completes the run, so the machine is terminal.
        assert!(machine.is_terminal());
        assert_eq!(machine.turns_taken(), 1);
        assert_eq!(machine.full_history().len(), 2);
        assert!(matches!(
            machine.state(),
            MachineState::Terminal(MachineOutcome::Completed { .. })
        ));
        machine.cancel();
        assert!(machine.is_cancelled());
    }

    #[test]
    fn resume_after_model_response_round_trips() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        machine.model_response(tool_response("echo", &["echo"], 10), 0);
        let snapshot = serde_json::to_string(&machine).expect("serialize");
        let mut restored: LoopMachine = serde_json::from_str(&snapshot).expect("deserialize");
        let a = machine.next_step(test_policy(5));
        let b = restored.next_step(test_policy(5));
        assert!(same_step(&a, &b), "steps diverged after round-trip");
    }

    #[test]
    fn resume_after_tool_results_round_trips() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        machine.model_response(tool_response("echo", &["echo"], 10), 0);
        let step = machine.next_step(test_policy(5));
        let MachineStep::CallTools { turn: _, calls } = &step else {
            panic!("expected CallTools, got {step:?}");
        };
        let results: Vec<Message> = calls
            .iter()
            .map(|c| {
                Message::new(
                    Role::User,
                    vec![MessagePart::tool_result(
                        c.call.id.clone(),
                        c.call.tool.clone(),
                        ToolContent::Text("ok".to_string()),
                        false,
                    )],
                )
            })
            .collect();
        machine.tool_results(results);
        let snapshot = serde_json::to_string(&machine).expect("serialize");
        let mut restored: LoopMachine = serde_json::from_str(&snapshot).expect("deserialize");
        let a = machine.next_step(test_policy(5));
        let b = restored.next_step(test_policy(5));
        assert!(same_step(&a, &b), "steps diverged after round-trip");
    }

    #[test]
    fn resume_after_compaction_result_round_trips() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        let _ = machine.next_step(policy); // CallLLM
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine)); // AwaitingTools
        let _ = machine.next_step(policy); // CallTools
        machine.tool_results(vec![Message::user(long_text(250))]); // → Start
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::Compact { .. }
        ));
        let compacted = vec![Message::user("compacted")];
        let tokens_after = count_vec_tokens(&compacted);
        machine.compaction_result(compacted, count_tokens(&machine), tokens_after);
        let snapshot = serde_json::to_string(&machine).expect("serialize");
        let mut restored: LoopMachine = serde_json::from_str(&snapshot).expect("deserialize");
        let a = machine.next_step(policy);
        let b = restored.next_step(policy);
        assert!(same_step(&a, &b), "steps diverged after round-trip");
    }

    #[test]
    fn a_snapshot_without_the_deferral_latch_round_trips() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        let _ = machine.next_step(policy);
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine));
        let _ = machine.next_step(policy);
        machine.tool_results(vec![Message::user(long_text(250))]);
        let _ = machine.next_step(policy);
        machine.compaction_deferred(count_tokens(&machine));
        assert!(
            machine.deferred_compaction,
            "the source latched the deferral"
        );

        let snapshot = serde_json::to_value(&machine).expect("serialize");
        let mut pre_change = snapshot;
        pre_change
            .as_object_mut()
            .expect("machine serializes as a JSON object")
            .remove("deferred_compaction");
        let restored: LoopMachine =
            serde_json::from_value(pre_change).expect("a pre-change snapshot deserializes");
        assert!(
            !restored.deferred_compaction,
            "the omitted latch defaults down — the pre-change semantic"
        );
    }

    #[test]
    fn max_turns_enforced_by_machine() {
        let mut machine = small_machine();
        // Turn 0.
        assert!(matches!(
            machine.next_step(test_policy(2)),
            MachineStep::CallLLM { turn: 0 }
        ));
        machine.model_response(tool_response("echo", &["echo"], 0), 0);
        let _ = machine.next_step(test_policy(2));
        machine.tool_results(vec![Message::user("r")]);
        // Turn 1.
        assert!(matches!(
            machine.next_step(test_policy(2)),
            MachineStep::CallLLM { turn: 1 }
        ));
        machine.model_response(tool_response("echo", &["echo"], 1), 0);
        let _ = machine.next_step(test_policy(2));
        machine.tool_results(vec![Message::user("r")]);
        // Turn 3 must be denied.
        match machine.next_step(test_policy(2)) {
            MachineStep::Done(MachineOutcome::MaxTurnsExceeded) => {}
            other => panic!("expected MaxTurnsExceeded, got {other:?}"),
        }
        assert!(machine.is_terminal());
    }

    #[test]
    fn rewind_to_a_length_observed_before_a_turn_removes_exactly_that_turn() {
        // History the host saw: one text turn, then a tool turn. The
        // host observed len 2 before the tool turn ran; rewinding
        // there must read as though the tool turn never happened.
        let tool_turn = vec![
            Message::new(
                Role::Assistant,
                vec![MessagePart::tool_call(
                    "call_1",
                    "grep",
                    serde_json::Value::Object(serde_json::Map::new()),
                )],
            ),
            Message::new(
                Role::User,
                vec![MessagePart::tool_result(
                    "call_1",
                    "grep",
                    ToolContent::Text("found".to_string()),
                    false,
                )],
            ),
        ];
        let mut history = vec![Message::user("hello"), Message::assistant("hi there")];
        history.extend(tool_turn);
        let mut machine = LoopMachine::from_history(history);
        let removed = machine
            .rewind_to(2)
            .expect("a between-runs rewind succeeds");
        assert_eq!(removed, 2, "exactly the tool turn's two messages leave");
        assert_eq!(
            machine.history().len(),
            2,
            "history reads as though the tool turn never ran"
        );
    }

    #[test]
    fn rewind_to_a_len_inside_a_turn_snaps_to_the_turn_start() {
        // A cut between a tool call and its result must never orphan
        // the pair; the cut snaps down to the turn's start.
        let mut history = vec![
            Message::user("hello"),
            Message::assistant("hi there"),
            Message::user("do a thing"),
        ];
        history.push(Message::new(
            Role::Assistant,
            vec![MessagePart::tool_call(
                "call_1",
                "grep",
                serde_json::Value::Object(serde_json::Map::new()),
            )],
        ));
        history.push(Message::new(
            Role::User,
            vec![MessagePart::tool_result(
                "call_1",
                "grep",
                ToolContent::Text("found".to_string()),
                false,
            )],
        ));
        let mut machine = LoopMachine::from_history(history);
        let removed = machine
            .rewind_to(4)
            .expect("a mid-turn len snaps, not errors");
        assert_eq!(
            removed, 2,
            "the whole tool turn leaves — call and result travel together"
        );
        let full = machine.full_history();
        let mut open: HashSet<&str> = HashSet::new();
        for message in &full {
            for part in &message.parts {
                match part {
                    MessagePart::ToolCall { id, .. } => {
                        open.insert(id.as_str());
                    }
                    MessagePart::ToolResult { call_id, .. } => {
                        open.remove(call_id.as_str());
                    }
                    _ => {}
                }
            }
        }
        assert!(
            open.is_empty(),
            "the pairing property survives the snap: {open:?} left open"
        );
    }

    #[test]
    fn rewind_to_refuses_while_a_turn_is_in_flight() {
        let mut machine = small_machine();
        machine.accept_input("go");
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::CallLLM { .. }
        ));
        let error = machine
            .rewind_to(0)
            .expect_err("an in-flight turn refuses the rewind");
        assert!(
            error.to_string().contains("while a turn is in flight"),
            "the refusal names why: {error}"
        );
        assert_eq!(
            machine.history().len(),
            1,
            "an refused rewind touches nothing"
        );
    }

    #[test]
    fn rewind_to_refuses_a_parked_machine() {
        let mut machine = small_machine();
        machine.accept_input("go");
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::CallLLM { .. }
        ));
        assert!(machine.park(), "a machine between steps parks");
        let error = machine
            .rewind_to(0)
            .expect_err("a parked machine refuses the rewind");
        assert!(
            matches!(&error, LoopError::InvalidInput(_)),
            "refused by name: {error}"
        );
        assert_eq!(
            machine.history().len(),
            1,
            "the refused rewind touches nothing"
        );
        assert!(
            machine.is_paused(),
            "and leaves the park exactly where it was"
        );
    }

    #[test]
    fn cancel_then_rewind_succeeds_once_the_run_resolves() {
        let mut machine = small_machine();
        machine.accept_input("go");
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::CallLLM { .. }
        ));
        machine.cancel();
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::Done(MachineOutcome::Cancelled)
        ));
        let removed = machine
            .rewind_to(0)
            .expect("a resolved cancel leaves the machine rewindsable");
        assert_eq!(removed, 1, "the committed history is gone");
        machine.accept_input("fresh");
        assert_eq!(
            machine.full_history().len(),
            1,
            "the machine accepts input again after rewinding to zero"
        );
    }

    #[test]
    fn guard_manual_compaction_admits_a_resting_machine() {
        let mut machine = small_machine();
        machine
            .guard_manual_compaction()
            .expect("a machine at Start admits the manual pass");
        machine.accept_input("go");
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::CallLLM { .. }
        ));
        machine.cancel();
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::Done(MachineOutcome::Cancelled)
        ));
        machine.discard_pending();
        machine
            .guard_manual_compaction()
            .expect("a terminal machine at rest with no staged input admits the pass");
    }

    #[test]
    fn guard_manual_compaction_refuses_while_a_turn_is_in_flight() {
        let mut machine = small_machine();
        machine.accept_input("go");
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::CallLLM { .. }
        ));
        let error = machine
            .guard_manual_compaction()
            .expect_err("an in-flight turn refuses the manual pass");
        assert!(
            error.to_string().contains("while a turn is in flight"),
            "the refusal names why, in text a host can display: {error}"
        );
    }

    #[test]
    fn guard_manual_compaction_refuses_while_input_is_staged() {
        let mut machine = small_machine();
        machine.accept_input("queued but never run");
        let error = machine
            .guard_manual_compaction()
            .expect_err("a staged prompt must not be compacted away before it runs");
        assert!(
            error.to_string().contains("staged"),
            "the refusal names the staged input, in text a host can display: {error}"
        );
        assert_eq!(
            machine.full_history().len(),
            machine.history().len() + 1,
            "the refusal changes nothing — the staged prompt still waits to run"
        );
    }

    #[test]
    fn install_manual_compaction_replaces_history_on_a_terminal_machine() {
        let mut machine = small_machine();
        machine.accept_input("go");
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::CallLLM { .. }
        ));
        machine.cancel();
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::Done(MachineOutcome::Cancelled)
        ));
        machine.discard_pending();
        machine
            .install_manual_compaction(vec![Message::user("a shorter telling")], 2, 7)
            .expect("a terminal machine at rest installs the compacted feed");
        assert_eq!(
            machine.full_history()[0].text_content(),
            "a shorter telling",
            "a terminal machine at rest takes the compacted feed — a host's /compact works between runs"
        );
        assert_eq!(
            machine.context_tokens(),
            7,
            "the recount lands beside the feed, terminal or not"
        );
        assert!(
            matches!(machine.state(), MachineState::Terminal(_)),
            "the install leaves the machine's own state where the guard found it"
        );
        machine.accept_input("fresh");
        assert_eq!(
            machine.full_history().last().unwrap().text_content(),
            "fresh",
            "the compacted machine resumes like any other"
        );
    }

    #[test]
    fn install_manual_compaction_preserves_the_pending_split() {
        let mut machine = small_machine();
        machine
            .install_manual_compaction(
                vec![Message::user("summary"), Message::assistant("in-flight")],
                1,
                3,
            )
            .expect("a resting machine takes the split install");
        assert_eq!(
            machine.history().len(),
            1,
            "the committed side holds the summary"
        );
        assert_eq!(
            machine.full_history().len(),
            2,
            "the merged view keeps the pass's split"
        );
        assert_eq!(
            machine.context_tokens(),
            3,
            "the figure lands with the feed"
        );
    }

    #[test]
    fn install_manual_compaction_refuses_a_turn_in_flight_and_keeps_the_conversation() {
        // The install is a public seam a host can reach without the
        // loop's wrapper; while tools are outstanding it must refuse
        // rather than replace the conversation the run still owes
        // results to.
        let mut machine = small_machine();
        machine.accept_input("go");
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::CallLLM { .. }
        ));
        machine.model_response(tool_response("echo", &["echo"], 10), 0);
        assert!(matches!(
            machine.state(),
            MachineState::AwaitingTools { .. }
        ));
        let conversation: Vec<(Role, String)> = machine
            .full_history()
            .iter()
            .map(|message| (message.role, message.text_content()))
            .collect();
        let refusal = machine
            .install_manual_compaction(vec![Message::user("a shorter telling")], 0, 1)
            .expect_err("a turn in flight refuses the install");
        assert!(
            matches!(refusal, LoopError::InvalidInput(_)),
            "the install refuses the way its guard does, got {refusal}"
        );
        let after: Vec<(Role, String)> = machine
            .full_history()
            .iter()
            .map(|message| (message.role, message.text_content()))
            .collect();
        assert_eq!(
            after, conversation,
            "an install while a turn is in flight keeps the conversation — \
             the outstanding tool-call message is the run's live state"
        );
    }

    #[test]
    fn install_manual_compaction_folds_adjacent_assistant_runs() {
        // A summary landing before an assistant-role preserved tail is
        // the shape strict providers reject outright; the install folds
        // the run the way the in-run adoption does so the shape never
        // reaches history or the wire.
        let mut machine = small_machine();
        machine
            .install_manual_compaction(
                vec![
                    Message::user("u"),
                    Message::assistant("the summary"),
                    Message::assistant("the kept tail"),
                ],
                3,
                5,
            )
            .expect("a resting machine installs the compacted feed");
        let history = machine.history();
        assert_eq!(
            history.len(),
            2,
            "the adjacent assistant run folds into one message"
        );
        assert_eq!(
            history.last().unwrap().text_content(),
            "the summary\n\nthe kept tail",
            "the fold keeps both tellings in order, summary first"
        );
        assert_eq!(
            machine.full_history().len(),
            2,
            "nothing staged — the fold stays inside the committed side"
        );
    }

    #[test]
    fn install_manual_compaction_keeps_a_staged_assistant_out_of_the_committed_feed() {
        // The fold must stay inside the committed side of the split:
        // folding first would merge a message the caller staged for
        // pending into committed history, where the next
        // `accept_input` could no longer discard it.
        let mut machine = small_machine();
        machine
            .install_manual_compaction(
                vec![
                    Message::assistant("the summary"),
                    Message::assistant("the staged tail"),
                ],
                1,
                4,
            )
            .expect("a resting machine takes the split install");
        assert_eq!(
            machine.history().len(),
            1,
            "the committed side holds exactly the messages before the split"
        );
        assert_eq!(
            machine.history()[0].text_content(),
            "the summary",
            "the fold never pulls a staged message across the commit boundary"
        );
        assert_eq!(
            machine.full_history().len(),
            2,
            "the staged tail still waits in pending, unfolded"
        );
    }

    #[test]
    fn install_manual_compaction_stages_a_tail_the_next_accept_input_discards() {
        // The split stages messages beyond `history_len` in pending,
        // and the next run's `accept_input` clears pending before
        // staging its own prompt — the tail never rides a request. A
        // direct caller that wants the whole feed committed passes
        // `history_len` equal to `messages.len()`.
        let mut machine = small_machine();
        machine
            .install_manual_compaction(
                vec![Message::user("summary"), Message::user("a staged tail")],
                1,
                3,
            )
            .expect("a resting machine takes the split install");
        assert_eq!(machine.history().len(), 1, "the split commits one");
        assert_eq!(machine.full_history().len(), 2, "the rest waits in pending");
        machine.accept_input("next");
        assert_eq!(
            machine
                .full_history()
                .iter()
                .map(Message::text_content)
                .collect::<Vec<_>>(),
            vec!["summary".to_string(), "next".to_string()],
            "the staged tail was discarded, never fed — only the new prompt runs"
        );
    }

    #[test]
    fn rewind_to_beyond_the_length_removes_nothing() {
        let mut machine = small_machine();
        let removed = machine
            .rewind_to(9)
            .expect("an out-of-range len is a no-op, not an error");
        assert_eq!(removed, 0, "nothing leaves");
        assert_eq!(machine.history().len(), 1, "history is untouched");
        let removed = machine.rewind_to(1).expect("len == length is a no-op too");
        assert_eq!(removed, 0, "the boundary itself removes nothing");
    }

    #[test]
    fn rewind_clears_the_deferred_compaction_latch() {
        // A stale latch from the dropped tail must not suppress a
        // legitimate trigger against the shorter history.
        let mut machine = small_machine();
        machine.deferred_compaction = true;
        machine
            .rewind_to(0)
            .expect("a between-runs rewind succeeds");
        assert!(
            !machine.deferred_compaction,
            "the latch re-arms with the history it now has"
        );
    }

    #[test]
    fn install_manual_compaction_clears_the_deferred_compaction_latch() {
        // A manual compaction installs a shorter feed the same way a
        // rewind does; a stale latch must not outlive it and suppress
        // the threshold against the recounted history.
        let mut machine = small_machine();
        machine.deferred_compaction = true;
        machine
            .install_manual_compaction(vec![Message::user("a shorter telling")], 2, 5)
            .expect("a resting machine installs the compacted feed");
        assert!(
            !machine.deferred_compaction,
            "the installed feed re-arms the threshold check naturally"
        );
    }

    #[test]
    fn rewind_to_zero_empties_history_and_the_machine_runs_again() {
        let mut machine = small_machine();
        let removed = machine.rewind_to(0).expect("a rewind to zero succeeds");
        assert_eq!(removed, 1);
        assert!(
            machine.history().is_empty(),
            "rewind to zero empties committed history"
        );
        machine.accept_input("start over");
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::CallLLM { .. }
        ));
    }

    #[test]
    fn cancel_returns_done_cancelled_at_next_step() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        machine.cancel();
        match machine.next_step(test_policy(5)) {
            MachineStep::Done(MachineOutcome::Cancelled) => {}
            other => panic!("expected Done(Cancelled), got {other:?}"),
        }
        // Idempotent: stays terminal-cancelled.
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::Done(MachineOutcome::Cancelled)
        ));
    }

    #[test]
    fn emergency_check_fires_even_with_auto_compact_disabled() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: false,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        machine.set_context_tokens(96);
        assert!(
            matches!(machine.next_step(policy), MachineStep::Compact { .. }),
            "the machine's 95% emergency check is not behind the auto_compact \
             toggle — only the threshold line is"
        );
    }

    #[test]
    fn cancel_during_awaiting_compaction_yields_done_cancelled_not_compact() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        let _ = machine.next_step(policy);
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine));
        let _ = machine.next_step(policy);
        machine.tool_results(vec![Message::user(long_text(250))]);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::Compact { .. }
        ));
        machine.cancel();
        assert!(
            matches!(
                machine.next_step(test_policy(5)),
                MachineStep::Done(MachineOutcome::Cancelled)
            ),
            "a cancel during AwaitingCompaction terminates the run — it does \
             not run the compaction it was holding"
        );
    }

    #[test]
    fn the_turn_budget_beats_emergency_compaction() {
        // turns_taken >= max_turns is decided before the emergency
        // check: a context at 97% of the window on the last permitted
        // turn ends MaxTurnsExceeded, not compaction-then-overflow.
        let policy = MachinePolicy {
            max_turns: 1,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user("q")]);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { .. }
        ));
        machine.model_response(tool_response("echo", &[], 10), 10);
        let _ = machine.next_step(policy);
        machine.tool_results(vec![Message::user("done")]);
        machine.set_context_tokens(97);

        assert!(
            matches!(
                machine.next_step(policy),
                MachineStep::Done(MachineOutcome::MaxTurnsExceeded)
            ),
            "the exhausted turn budget wins over the emergency compaction \
             the same step could request"
        );
    }

    #[test]
    fn a_fresh_machine_reports_zero_context_tokens() {
        let machine = LoopMachine::from_history(vec![Message::user("seed")]);
        assert_eq!(
            machine.context_tokens(),
            0,
            "a machine seeded from history starts its context estimate at zero — the driver feeds the real figure at run start"
        );
    }

    #[test]
    fn the_context_tokens_getter_returns_the_last_fed_estimate() {
        let mut machine = LoopMachine::from_history(vec![Message::user("seed")]);
        machine.set_context_tokens(500);
        assert_eq!(
            machine.context_tokens(),
            500,
            "the getter returns the last fed estimate — the figure the compaction trigger evaluates"
        );
        assert!(matches!(
            machine.next_step(test_policy(0)),
            MachineStep::Done(MachineOutcome::MaxTurnsExceeded)
        ));
        machine.set_context_tokens(999);
        assert_eq!(
            machine.context_tokens(),
            500,
            "a terminal machine freezes its estimate — the setter no-ops and the getter reports the figure the run ended with"
        );
    }

    #[test]
    fn compaction_shrinks_the_exposed_context_size() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        let _ = machine.next_step(policy);
        machine.model_response(tool_response("echo", &["echo"], 0), 90);
        assert_eq!(
            machine.context_tokens(),
            90,
            "the estimate the driver fed with the model response reads back verbatim"
        );
        let _ = machine.next_step(policy);
        machine.tool_results(vec![Message::user(long_text(250))]);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::Compact { .. }
        ));
        machine.compaction_result(vec![Message::user("compacted")], 90, 40);
        assert_eq!(
            machine.context_tokens(),
            40,
            "a compaction pass replaces the estimate with the compacted size"
        );
    }

    #[test]
    fn fail_during_awaiting_tools_yields_done_failed() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        machine.model_response(tool_response("search", &[], 10), 10);
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::CallTools { .. }
        ));
        let err = LoopError::Api("dispatch exploded".to_string());
        machine.fail(err.clone());
        assert!(
            matches!(
                machine.next_step(test_policy(5)),
                MachineStep::Done(MachineOutcome::Failed { error }) if error == err
            ),
            "a dispatch failure during AwaitingTools is terminal"
        );
    }

    #[test]
    fn inject_during_awaiting_model_is_consumed_after_the_in_flight_turn() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        machine.inject(Message::user("interjected"));

        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine));
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::CallTools { .. }
        ));
        machine.tool_results(vec![Message::user("tool-out")]);
        assert!(
            machine
                .full_history()
                .iter()
                .any(|m| m.text_content() == "interjected"),
            "the injection waited out the whole in-flight turn cycle"
        );
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::CallLLM { turn: 1 }
        ));
    }

    #[test]
    fn accept_followup_continues_the_turn_sequence_within_the_shared_budget() {
        let mut machine = small_machine();
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::CallLLM { turn: 0 }
        ));
        machine.model_response(text_response("first", 10, 5), 15);
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::Done(MachineOutcome::Completed { .. })
        ));

        machine.accept_followup("one more");
        assert!(
            !machine.is_terminal(),
            "a completed machine reopens for its continuation turn"
        );
        assert!(
            matches!(
                machine.next_step(test_policy(3)),
                MachineStep::CallLLM { turn: 1 }
            ),
            "the continuation's turn index continues the run's sequence — \
             turn 1, never a restarted turn 0"
        );
        machine.model_response(text_response("second", 10, 5), 15);
        assert!(matches!(
            machine.next_step(test_policy(3)),
            MachineStep::Done(MachineOutcome::Completed { .. })
        ));

        machine.accept_followup("and another");
        assert!(
            matches!(
                machine.next_step(test_policy(2)),
                MachineStep::Done(MachineOutcome::MaxTurnsExceeded)
            ),
            "the continuation spends from the same turn budget — two turns \
             taken against a limit of two refuse a third, no second grant"
        );
    }

    #[test]
    fn accept_input_on_a_terminal_machine_starts_a_clean_run() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        machine.model_response(text_response("done", 10, 5), 15);
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::Done(MachineOutcome::Completed { .. })
        ));
        assert!(machine.is_terminal());

        machine.accept_input("fresh start");
        assert!(
            !machine.is_terminal(),
            "accept_input resurrects the machine — a session runs many runs"
        );
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::CallLLM { turn: 0 }
        ));
        assert!(
            machine
                .full_history()
                .iter()
                .any(|m| m.text_content() == "fresh start")
        );
    }

    #[test]
    fn fail_returns_done_failed_at_next_step() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        let err = LoopError::Api("stream failed".to_string());
        machine.fail(err.clone());
        match machine.next_step(test_policy(5)) {
            MachineStep::Done(MachineOutcome::Failed { error }) => {
                assert_eq!(error, err);
            }
            other => panic!("expected Done(Failed), got {other:?}"),
        }
        assert!(machine.is_terminal());
    }

    #[test]
    fn failed_outcome_survives_round_trip() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        let err = LoopError::Api("stream failed".to_string());
        machine.fail(err.clone());
        let snapshot = serde_json::to_string(&machine).expect("serialize");
        let mut restored: LoopMachine = serde_json::from_str(&snapshot).expect("deserialize");
        match restored.next_step(test_policy(5)) {
            MachineStep::Done(MachineOutcome::Failed { error }) => {
                assert_eq!(error, err, "failure record survives round-trip");
            }
            other => panic!("expected Done(Failed) after resume, got {other:?}"),
        }
    }

    #[test]
    fn unknown_tool_call_gets_preresolved_result() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        machine.model_response(tool_response("ghost", &["echo", "ls"], 3), 0);
        let step = machine.next_step(test_policy(5));
        let MachineStep::CallTools { turn: _, calls } = step else {
            panic!("expected CallTools, got {step:?}");
        };
        let call = calls.first().expect("one call");
        let result = call
            .preresolved_result
            .as_ref()
            .expect("unknown tool has a preresolved result");
        assert_eq!(result.role, Role::User);
        assert!(result.parts.iter().any(|p| match p {
            MessagePart::ToolResult { is_error, .. } => *is_error == Some(true),
            _ => false,
        }));
    }

    #[test]
    fn known_tool_call_emits_plain_pending_call() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        machine.model_response(tool_response("echo", &["echo", "ls"], 3), 0);
        let step = machine.next_step(test_policy(5));
        let MachineStep::CallTools { turn: _, calls } = step else {
            panic!("expected CallTools, got {step:?}");
        };
        let call = calls.first().expect("one call");
        assert!(
            call.preresolved_result.is_none(),
            "known tool has no preresolved result"
        );
    }

    #[test]
    fn compaction_triggered_when_tokens_exceed_threshold() {
        // window = 100, threshold = 50% ⇒ compact once estimate > 50 tokens.
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { .. }
        ));
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine));
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallTools { .. }
        ));
        machine.tool_results(vec![Message::user(long_text(250))]);
        match machine.next_step(policy) {
            MachineStep::Compact { reason } => {
                assert_eq!(reason, CompactReason::ThresholdExceeded);
            }
            other => panic!("expected Compact, got {other:?}"),
        }
    }

    #[test]
    fn exactly_at_the_threshold_does_not_compact_until_exceeded() {
        // window 200_000, threshold 80 -> the trigger line is 160_000.
        // The comparison is strict: sitting exactly on the line serves.
        let mut machine = small_machine();
        machine.set_context_tokens(160_000);
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::CallLLM { .. }
        ));
        machine.set_context_tokens(160_001);
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::Compact { .. }
        ));
    }

    #[test]
    fn exactly_at_the_emergency_line_compacts() {
        // The 95% emergency line is inclusive: exactly 190_000 of
        // 200_000 fires — even with auto-compaction off.
        let mut machine = small_machine();
        machine.set_context_tokens(190_000);
        let mut policy = test_policy(5);
        policy.auto_compact = false;
        match machine.next_step(policy) {
            MachineStep::Compact { reason } => {
                assert_eq!(reason, CompactReason::Emergency);
            }
            other => panic!("expected emergency Compact at the line, got {other:?}"),
        }
    }

    #[test]
    fn compaction_noop_reports_whether_the_unchanged_feed_was_accepted() {
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(400))]);
        machine.pending.push(Message::user(long_text(50)));
        assert!(
            machine.compaction_noop(900, 600),
            "a shrinking feed advances the machine"
        );
        assert!(matches!(machine.state(), MachineState::Start));
        assert_eq!(
            machine.history().len(),
            1,
            "an accepted no-op must not commit pending messages"
        );
        assert_eq!(
            machine.pending.len(),
            1,
            "an accepted no-op must not clear pending messages"
        );
        assert!(
            !machine.compaction_noop(600, 600),
            "an unchanged feed trips the no-progress guard"
        );
        assert!(matches!(
            machine.state(),
            MachineState::Terminal(MachineOutcome::Failed {
                error: LoopError::CompactionStalled { .. }
            })
        ));
    }

    #[test]
    fn compaction_noop_from_awaiting_compaction_advances_and_keeps_pending() {
        // The driver feeds the no-op after a `MachineStep::Compact`, when
        // the machine sits in AwaitingCompaction — so that is the state
        // whose acceptance the transition must be pinned in, not only
        // the Start-state path the sibling test walks.
        let mut machine = small_machine();
        machine.pending.push(Message::user(long_text(50)));
        machine.set_context_tokens(160_001);
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::Compact { .. }
        ));
        assert!(matches!(
            machine.state(),
            MachineState::AwaitingCompaction { .. }
        ));
        assert!(
            machine.compaction_noop(900, 600),
            "a shrinking no-op is accepted from AwaitingCompaction"
        );
        assert!(matches!(machine.state(), MachineState::Start));
        assert_eq!(
            machine.pending.len(),
            1,
            "an accepted no-op must not clear the pending queue"
        );
        assert_eq!(
            machine.history().len(),
            1,
            "an accepted no-op must not commit the pending queue"
        );
    }

    #[test]
    fn emergency_compaction_fires_at_95_percent() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: false,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(400))]);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallLLM { .. }
        ));
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine));
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::CallTools { .. }
        ));
        machine.tool_results(vec![Message::user(long_text(400))]);
        match machine.next_step(policy) {
            MachineStep::Compact { reason } => {
                assert_eq!(reason, CompactReason::Emergency);
            }
            other => panic!("expected emergency Compact, got {other:?}"),
        }
    }

    #[test]
    fn compaction_result_coalesces_an_adjacent_assistant_pair() {
        // The f8e96a6a shape: a compactor's summary lands as its own
        // assistant message directly before a preserved tail that
        // opens with one - two adjacent assistants, which strict
        // providers (zai's GLM) reject outright. The adopting seam
        // coalesces: the summary's parts join the tail's message,
        // the glued shape the rebuild path already produces.
        let mut machine = LoopMachine::from_history(Vec::new());
        machine.compaction_result(
            vec![
                Message::assistant("SUMMARY: the task so far."),
                Message::assistant("tail turn in flight"),
            ],
            100,
            50,
        );
        let history = machine.history();
        assert_eq!(
            history.len(),
            1,
            "the pair is one message: {:?}",
            history
                .iter()
                .map(crate::message::Message::text_content)
                .collect::<Vec<_>>()
        );
        assert_eq!(history[0].role, Role::Assistant);
        let text = history[0].text_content();
        assert!(
            text.starts_with("SUMMARY: the task so far.") && text.contains("tail turn in flight"),
            "the summary's parts ride first, then the tail's: {text:?}"
        );
        assert!(
            !history
                .windows(2)
                .any(|pair| pair[0].role == Role::Assistant && pair[1].role == Role::Assistant),
            "the assembled machine never carries two adjacent assistant messages"
        );
    }

    #[test]
    fn compaction_result_replaces_history() {
        // window = 100, threshold = 50 ⇒ compact once tokens > 50.
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        // Drive a tool-call turn past the threshold so the next step compacts.
        let _ = machine.next_step(policy); // CallLLM
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine)); // AwaitingTools
        let _ = machine.next_step(policy); // CallTools
        machine.tool_results(vec![Message::user(long_text(250))]); // → Start
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::Compact { .. }
        ));
        let compacted = vec![Message::user("compacted-only")];
        let tokens_after = count_vec_tokens(&compacted);
        machine.compaction_result(compacted.clone(), count_tokens(&machine), tokens_after);
        // Compare by serialized form: Message is not PartialEq.
        let got = serde_json::to_string(&machine.full_history()).expect("serialize history");
        let want = serde_json::to_string(&compacted).expect("serialize expected");
        assert_eq!(got, want, "history must be replaced by the compacted slice");
        // After compaction the next step is the deferred CallLLM.
        assert!(matches!(
            machine.next_step(test_policy(5)),
            MachineStep::CallLLM { .. }
        ));
    }

    #[test]
    fn compaction_includes_pending_messages() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user("from previous run")]);
        machine.accept_input("current run input");
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine));
        let _ = machine.next_step(policy);
        machine.tool_results(vec![Message::user("tool-out")]);

        let full = machine.full_history();
        assert!(
            full.len() >= 4,
            "full_history must include both committed history and pending messages; \
             got {} messages",
            full.len()
        );
    }

    #[test]
    fn compaction_result_clears_pending() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        let _ = machine.next_step(policy);
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine));
        let _ = machine.next_step(policy);
        machine.tool_results(vec![Message::user(long_text(250))]);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::Compact { .. }
        ));
        let compacted = vec![Message::user("compacted")];
        let tokens_after = count_vec_tokens(&compacted);
        machine.compaction_result(compacted, count_tokens(&machine), tokens_after);

        assert_eq!(
            machine.history().len(),
            1,
            "history must contain only the compacted message"
        );
        assert_eq!(
            machine.full_history().len(),
            1,
            "pending must be cleared after compaction"
        );
    }

    #[test]
    fn compaction_no_progress_terminates_not_loops() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        let _ = machine.next_step(policy);
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine));
        let _ = machine.next_step(policy);
        machine.tool_results(vec![Message::user(long_text(250))]);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::Compact { .. }
        ));
        let tokens_before = count_tokens(&machine);
        machine.compaction_result(
            vec![Message::user("compacted")],
            tokens_before,
            tokens_before,
        );

        match machine.next_step(policy) {
            MachineStep::Done(MachineOutcome::Failed {
                error: LoopError::CompactionStalled { used },
            }) => assert_eq!(
                used, tokens_before,
                "the stall reports the un-shrunk post-pass size"
            ),
            other => {
                panic!(
                    "no-progress compaction must terminate with CompactionStalled, got {other:?}"
                )
            }
        }
    }

    #[test]
    fn the_no_progress_guard_names_the_stall_not_a_bogus_limit() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        let _ = machine.next_step(policy);
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine));
        let _ = machine.next_step(policy);
        machine.tool_results(vec![Message::user(long_text(250))]);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::Compact { .. }
        ));
        let tokens_before = count_tokens(&machine);
        machine.compaction_result(
            vec![Message::user("compacted")],
            tokens_before,
            tokens_before,
        );

        let MachineStep::Done(MachineOutcome::Failed {
            error: LoopError::CompactionStalled { used },
        }) = machine.next_step(policy)
        else {
            panic!("the no-progress guard terminates the run as a stall");
        };
        assert_eq!(used, tokens_before);
        let rendered = LoopError::CompactionStalled { used }.to_string();
        assert!(
            rendered.contains("made no progress"),
            "the wording names the stall: {rendered}"
        );
        assert!(
            !rendered.contains(&format!("of {used} tokens")),
            "a stall claims no token limit — the pre-fix wording read as a \
             budget the run never exceeded: {rendered}"
        );
    }

    #[test]
    fn compaction_progress_continues_normally() {
        let policy = MachinePolicy {
            max_turns: 5,
            context_window: 100,
            compact_threshold: 50,
            auto_compact: true,
        };
        let mut machine = LoopMachine::from_history(vec![Message::user(long_text(250))]);
        let _ = machine.next_step(policy);
        machine.model_response(tool_response("echo", &["echo"], 0), count_tokens(&machine));
        let _ = machine.next_step(policy);
        machine.tool_results(vec![Message::user(long_text(250))]);
        assert!(matches!(
            machine.next_step(policy),
            MachineStep::Compact { .. }
        ));
        let tokens_before = count_tokens(&machine);
        machine.compaction_result(vec![Message::user("compacted")], tokens_before, 30);

        assert!(
            matches!(machine.next_step(policy), MachineStep::CallLLM { .. }),
            "compaction that reduced tokens must continue to CallLLM"
        );
    }

    #[test]
    fn history_accumulates_user_assistant_tool_round() {
        let mut machine = small_machine();
        let _ = machine.next_step(test_policy(5));
        machine.model_response(tool_response("echo", &["echo"], 1), 0);
        let step = machine.next_step(test_policy(5));
        let MachineStep::CallTools { turn: _, calls } = step else {
            panic!("expected CallTools, got {step:?}");
        };
        let result = Message::new(
            Role::User,
            calls
                .iter()
                .map(|c| {
                    MessagePart::tool_result(
                        c.call.id.clone(),
                        c.call.tool.clone(),
                        ToolContent::Text("ok".to_string()),
                        false,
                    )
                })
                .collect(),
        );
        machine.tool_results(vec![result]);

        let roles: Vec<Role> = machine.full_history().iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            vec![Role::User, Role::Assistant, Role::User],
            "history must be [user, assistant, tool_result(user)]"
        );
    }

    #[test]
    fn compact_reason_is_serde() {
        for reason in [
            CompactReason::ThresholdExceeded,
            CompactReason::Emergency,
            CompactReason::Manual,
        ] {
            let text = serde_json::to_string(&reason).expect("serialize");
            let back: CompactReason = serde_json::from_str(&text).expect("deserialize");
            assert_eq!(back, reason);
        }
    }

    fn make_call() -> ToolCall {
        ToolCall {
            id: "test".to_string(),
            tool: "Read".to_string(),
            input: serde_json::json!({"path": "/tmp"}),
        }
    }

    #[test]
    fn input_fix_accepts_json_object() {
        use crate::reflection::{Correction, CorrectionResult, CorrectionType};
        let mut call = ToolCall {
            id: "test".to_string(),
            tool: "Read".to_string(),
            input: serde_json::json!({"path": "/tmp"}),
        };
        let correction = Correction {
            correction_type: CorrectionType::InputFix,
            description: "fix path".into(),
            modified_input: Some(serde_json::json!({"path": "/tmp/fixed"})),
            alternative_tool: None,
            guidance: None,
        };
        let result = call.apply_correction(&correction);
        assert!(matches!(result, CorrectionResult::Applied));
        assert_eq!(call.input, serde_json::json!({"path": "/tmp/fixed"}));
    }

    #[test]
    fn input_fix_fails_when_modified_input_missing() {
        use crate::reflection::{Correction, CorrectionResult, CorrectionType};
        let mut call = make_call();
        let correction = Correction {
            correction_type: CorrectionType::InputFix,
            description: "fix path".into(),
            modified_input: None,
            alternative_tool: None,
            guidance: None,
        };
        let result = call.apply_correction(&correction);
        assert!(matches!(result, CorrectionResult::Failed(_)));
    }

    #[test]
    fn input_fix_fails_when_modified_input_not_object() {
        use crate::reflection::{Correction, CorrectionResult, CorrectionType};
        let mut call = make_call();
        let correction = Correction {
            correction_type: CorrectionType::InputFix,
            description: "fix path".into(),
            modified_input: Some(serde_json::json!("not an object")),
            alternative_tool: None,
            guidance: None,
        };
        let result = call.apply_correction(&correction);
        assert!(matches!(result, CorrectionResult::Failed(_)));
    }

    #[test]
    fn tool_change_swaps_tool_name() {
        use crate::reflection::{Correction, CorrectionResult, CorrectionType};
        let mut call = make_call();
        let correction = Correction {
            correction_type: CorrectionType::ToolChange,
            description: "use alt tool".into(),
            modified_input: None,
            alternative_tool: Some("Write".into()),
            guidance: None,
        };
        let result = call.apply_correction(&correction);
        assert!(matches!(result, CorrectionResult::Applied));
        assert_eq!(call.tool, "Write");
    }

    #[test]
    fn tool_change_fails_without_alternative() {
        use crate::reflection::{Correction, CorrectionResult, CorrectionType};
        let mut call = make_call();
        let correction = Correction {
            correction_type: CorrectionType::ToolChange,
            description: "use alt tool".into(),
            modified_input: None,
            alternative_tool: None,
            guidance: None,
        };
        let result = call.apply_correction(&correction);
        assert!(matches!(result, CorrectionResult::Failed(_)));
    }

    #[test]
    fn prerequisite_fix_approach_change_escalate_all_skip() {
        use crate::reflection::{Correction, CorrectionResult, CorrectionType};
        let mut call = make_call();
        for ct in [
            CorrectionType::PrerequisiteFix,
            CorrectionType::ApproachChange,
            CorrectionType::Escalate,
        ] {
            let correction = Correction {
                correction_type: ct,
                description: "n/a".into(),
                modified_input: None,
                alternative_tool: None,
                guidance: None,
            };
            let result = call.apply_correction(&correction);
            assert!(
                matches!(result, CorrectionResult::Skipped),
                "{ct:?} should skip"
            );
        }
    }

    #[test]
    fn configs_carry_no_model_field() {
        use crate::config::SessionConfig;
        let session = SessionConfig::default();
        let _: &Option<String> = &session.system_prompt;
        let _: u64 = session.context_window;

        let run = crate::engine::RunConfig::default();
        let _: usize = run.max_turns;
        let _ = run.parallel_tool_dispatch;
    }

    #[test]
    fn repolling_next_step_returns_the_same_call_tools_step() {
        let mut machine = small_machine();
        let step = machine.next_step(test_policy(5));
        assert!(matches!(step, MachineStep::CallLLM { .. }));
        machine.model_response(tool_response("Read", &["Read"], 10), 10);

        let first = machine.next_step(test_policy(5));
        let MachineStep::CallTools { calls, .. } = &first else {
            panic!("expected CallTools, got {first:?}");
        };
        assert_eq!(calls.len(), 1);

        let second = machine.next_step(test_policy(5));
        assert!(
            same_step(&first, &second),
            "next_step doc: pure and idempotent — a repoll returned {second:?}"
        );

        machine.tool_results(vec![Message::user("result")]);
        let after_feed = machine.next_step(test_policy(5));
        assert!(
            matches!(after_feed, MachineStep::CallLLM { .. }),
            "tool_results consumes the pending calls — the next step advances, got {after_feed:?}"
        );
    }

    #[test]
    fn unpark_restores_the_exact_state_the_machine_parked_from() {
        let mut machine = small_machine();
        machine.accept_input("look it up");
        machine.set_context_tokens(190_000);
        assert!(
            matches!(
                machine.next_step(test_policy(5)),
                MachineStep::Compact { .. }
            ),
            "the fixture stands on a step a reset to Start could not reproduce"
        );
        let prior = machine.state();
        assert!(
            matches!(prior, MachineState::AwaitingCompaction { .. }),
            "namely the one waiting on compaction: {prior:?}"
        );

        assert!(machine.park(), "a machine between steps parks");
        assert!(machine.is_paused(), "and reads as parked");
        assert!(!machine.is_terminal(), "parked is not terminal");
        assert_eq!(machine.turns_taken(), 0, "the turn count stays as it was");
        let parked = machine.state();
        assert!(
            matches!(
                machine.next_step(test_policy(5)),
                MachineStep::Done(MachineOutcome::Paused { after_turn: 0 })
            ),
            "a parked machine reports the pause"
        );
        assert_eq!(
            machine.state(),
            parked,
            "next_step on a parked machine leaves the state alone"
        );

        assert!(machine.unpark(), "un-parking restores");
        assert!(!machine.is_paused());
        assert_eq!(
            machine.state(),
            prior,
            "to exactly the state it parked from"
        );
        assert!(
            matches!(
                machine.next_step(test_policy(5)),
                MachineStep::Compact { .. }
            ),
            "so the step a driver reads after un-parking is the one the pause pre-empted"
        );
    }

    #[test]
    fn park_refuses_a_terminal_or_parked_machine_and_unpark_leaves_a_running_one_alone() {
        let mut machine = small_machine();
        machine.accept_input("look it up");
        assert!(
            !machine.unpark(),
            "un-parking a machine that was not parked does nothing"
        );
        assert_eq!(
            machine.state(),
            MachineState::Start,
            "and leaves it where it was"
        );

        assert!(machine.park());
        let parked = machine.state();
        assert!(!machine.park(), "a parked machine does not park twice");
        assert_eq!(machine.state(), parked);

        machine.unpark();
        machine.fail(crate::error::LoopError::Api("wire down".into()));
        assert!(machine.is_terminal());
        assert!(!machine.park(), "a terminal machine does not park");
    }

    #[test]
    fn a_parked_machine_answers_paused_whatever_the_cancelled_flag_says() {
        let mut machine = small_machine();
        machine.accept_input("look it up");
        assert!(machine.park());
        machine.cancel();
        assert!(
            matches!(
                machine.next_step(test_policy(5)),
                MachineStep::Done(MachineOutcome::Paused { after_turn: 0 })
            ),
            "a parked machine is not cancelled through next_step"
        );
        assert!(
            machine.is_paused(),
            "it stays parked until a driver un-parks it"
        );
        assert!(machine.unpark());
        assert!(
            matches!(
                machine.next_step(test_policy(5)),
                MachineStep::Done(MachineOutcome::Cancelled)
            ),
            "un-parked, the cancellation it was carrying lands"
        );
    }

    fn provider_event_part() -> MessagePart {
        MessagePart::provider_event(
            "anthropic",
            "server_tool_use",
            serde_json::json!({ "type": "server_tool_use", "id": "srvtoolu_1" }),
        )
    }

    fn open_phase_over(machine: &mut LoopMachine, ids: &[&str]) {
        machine.accept_input("go on");
        let _ = machine.next_step(MachinePolicy {
            max_turns: 5,
            context_window: 0,
            compact_threshold: 0,
            auto_compact: false,
        });
        machine.model_response(calls_response(ids), 0);
    }

    #[test]
    fn a_strip_keeps_a_message_that_was_always_empty() {
        // An empty part list is a message that says nothing, and valid as it
        // stands. The downgrade removes the messages it emptied; one it never
        // touched stays as it was, and is not counted as removed.
        let mut machine = LoopMachine::from_history(vec![
            Message::user("look it up"),
            Message::new(Role::Assistant, Vec::new()),
        ]);
        assert_eq!(
            machine.strip_provider_events(),
            0,
            "nothing was stripped, so nothing was counted"
        );
        assert_eq!(
            machine.history().len(),
            2,
            "the message that was already empty stays: {:?}",
            machine.history()
        );
        assert!(machine.history()[1].parts.is_empty());
    }

    #[test]
    fn a_strip_clears_the_event_parts_a_committed_result_carries() {
        // A host commits a result message through the machine and the parts
        // it carries are kept as they came. One carrying a provider event is
        // refused by a build that predates the part just as one in the
        // history is, so the strip reaches the slots of an open phase too —
        // and each slot keeps its result.
        let mut machine = LoopMachine::from_history(vec![Message::user("read it")]);
        open_phase_over(&mut machine, &["call-1", "call-2"]);
        let mut first = result_message("call-1", "first");
        first.parts.push(provider_event_part());
        machine.tool_result(first);
        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "the slot answers its call"
        );
        assert_eq!(
            machine.strip_provider_events(),
            1,
            "the one event part, out of the committed slot"
        );
        let committed: Vec<&Message> = machine.committed_tool_results().collect();
        assert_eq!(committed.len(), 1, "the slot is still answered");
        assert!(
            committed[0]
                .parts
                .iter()
                .all(|part| !matches!(part, MessagePart::ProviderEvent { .. })),
            "and nothing an older build cannot read is left in it: {:?}",
            committed[0]
        );
    }

    #[test]
    fn a_strip_reaches_the_preresolved_result_a_pending_call_holds() {
        // The machine's own preresolved result is a single synthetic error
        // part, but the field is public and serialized in a checkpoint, so a
        // host-authored one can carry an event there — and an older reader
        // refuses the whole file over it. The strip reaches the result the
        // way it reaches an answered slot, and a result it empties goes,
        // leaving the call owed to its driver like any other.
        let policy = test_policy(5);
        let mut machine = LoopMachine::from_history(vec![Message::user("read it")]);
        machine.accept_input("work");
        let _ = machine.next_step(policy);
        machine.model_response(
            ModelResponse {
                message: Message::new(
                    Role::Assistant,
                    vec![
                        MessagePart::tool_call(
                            "call-1",
                            "echo",
                            Value::Object(serde_json::Map::new()),
                        ),
                        MessagePart::tool_call(
                            "call-2",
                            "ghost",
                            Value::Object(serde_json::Map::new()),
                        ),
                    ],
                ),
                input_tokens: 10,
                output_tokens: 10,
                stop_reason: StopReason::ToolCall,
                available_tools: vec!["echo".to_string()],
            },
            0,
        );
        let suppressed = machine.pending_tools[1]
            .preresolved_result
            .as_mut()
            .expect("the unknown call carries a synthetic error result");
        suppressed.parts.push(provider_event_part());
        assert_eq!(
            machine.strip_provider_events(),
            1,
            "the event part in the pending call's own result goes"
        );
        let kept = machine.pending_tools[1]
            .preresolved_result
            .as_ref()
            .expect("and the call keeps the result the machine built for it");
        assert_eq!(
            kept.parts.len(),
            1,
            "the synthetic error part stays: {kept:?}"
        );

        for pending in &mut machine.pending_tools {
            pending.preresolved_result =
                Some(Message::new(Role::User, vec![provider_event_part()]));
        }
        assert_eq!(
            machine.strip_provider_events(),
            2,
            "an event part that is all a preresolved result holds goes too"
        );
        assert!(
            machine
                .pending_tools
                .iter()
                .all(|pending| pending.preresolved_result.is_none()),
            "and a result the drop emptied goes, leaving the call owed to its driver"
        );
    }

    #[test]
    fn a_strip_rebases_an_open_phases_request_so_a_completed_result_stays() {
        // The place a tool phase's request sits at is an index into the
        // conversation. Removing a message ahead of it moves the request, and
        // an index left where it was points past the request: a salvage then
        // reads the phase as belonging to one the conversation no longer
        // holds, clears the result already committed, and lists the answered
        // call as owed again.
        let mut machine = LoopMachine::from_history(vec![
            Message::user("read both files"),
            Message::new(Role::Assistant, vec![provider_event_part()]),
        ]);
        open_phase_over(&mut machine, &["call-1", "call-2"]);
        let at = machine
            .request_at
            .expect("the phase records where its request sits");
        assert_eq!(at, 3, "the request is the last message of the conversation");
        machine.tool_result(result_message("call-1", "first"));
        machine.commit_pending();
        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "one call is answered"
        );

        assert_eq!(
            machine.strip_provider_events(),
            1,
            "the event-only message ahead of the request goes"
        );
        assert_eq!(
            machine.request_at,
            Some(at.saturating_sub(1)),
            "and the request's place moves up with it"
        );

        let dropped = machine.salvage_pending();
        assert!(
            dropped.is_empty(),
            "everything committed is coherent, so nothing is dropped: {dropped:?}"
        );
        assert_eq!(
            machine.committed_tool_results().count(),
            1,
            "the completed result stays committed"
        );
        assert!(
            machine.call_is_owed(1),
            "and only the call nobody answered is still owed"
        );
        assert!(
            !machine.call_is_owed(0),
            "the answered call is not owed again"
        );
    }

    #[test]
    fn a_strip_that_takes_the_requests_own_message_closes_the_phase() {
        // A request message is a tool-call message and never event-only, so a
        // real strip never removes one. The place a phase recorded is rebased
        // against what went all the same, and the defensive arm is pinned
        // here: an index whose message went goes with it, rather than sliding
        // onto whatever took that place — a salvage would read the phase as
        // belonging to that other message.
        let mut machine = LoopMachine::from_history(vec![
            Message::user("read it"),
            Message::new(Role::Assistant, vec![provider_event_part()]),
        ]);
        machine.request_at = Some(1);
        assert_eq!(
            machine.strip_provider_events(),
            1,
            "the event-only message goes"
        );
        assert_eq!(
            machine.request_at, None,
            "and a phase whose request message went has no place at all"
        );
    }
}
