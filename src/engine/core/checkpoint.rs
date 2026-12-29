//! A run's complete state at a pause, so the run can be resumed later.
//!
//! [`Checkpoint`] is what [`BareLoop::checkpoint`](crate::engine::BareLoop::checkpoint)
//! hands back and [`BareLoop::resume`](crate::engine::BareLoop::resume)
//! takes: the parked machine with its history, the run record with the
//! turns it completed, the session it belongs to, and everything a fresh
//! construction would have started at zero — the usage anchor and the
//! estimate calibration, the budget gate's tallies, and any steering the
//! run had not drained yet. A loop resumed from a checkpoint is un-parked
//! to the step the pause pre-empted and is budgeted and calibrated as
//! though it had never stopped; the run its host starts on it is a new
//! run over the committed history.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::lifecycle::{Run, ToolCall};
use super::machine::LoopMachine;

/// A run's complete state at a pause.
///
/// Built by [`BareLoop::checkpoint`](crate::engine::BareLoop::checkpoint)
/// and consumed by [`BareLoop::resume`](crate::engine::BareLoop::resume);
/// serialized whole, so a checkpoint can be written out and resumed in
/// another process — except the run record's clock instants, which do not
/// serialize: a restored run's duration reads zero and its end is unset.
/// The format is the message format: a checkpoint any of whose messages
/// carries a [`ProviderEvent`](crate::message::MessagePart::ProviderEvent)
/// part — the machine's history or the steering leftovers it hands on —
/// reads only with the crate version that knows that part, and an older
/// binary refuses the whole checkpoint at the edge rather than resuming
/// without it. A host that hands checkpoints between versions of this
/// crate keeps them on one version, or resumes them before the first of
/// their messages holds one.
/// The machine is parked
/// ([`MachineState::Paused`](super::MachineState::Paused)) — `resume`
/// refuses a checkpoint whose machine is not.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint {
    /// The parked machine, with the conversation history and the step to
    /// resume from.
    ///
    /// Cloned from the loop at the pause, pending buffer included as the
    /// driver committed it; `resume` refuses a checkpoint whose machine is
    /// not [`Paused`](super::MachineState::Paused).
    pub machine: LoopMachine,

    /// The session the run belongs to.
    ///
    /// Restored onto the resumed loop, so observers and trajectory see
    /// the continued run under the id the paused one had.
    pub session_id: Uuid,

    /// The run record, with the turns it completed and `paused_at` set.
    ///
    /// Reinstated as the resumed session's current run, so a host reading
    /// the session sees the paused run's turns until the resumed run
    /// starts its own record.
    pub run: Run,

    /// The budget gate's tallies at the pause, when a gate is configured.
    ///
    /// `None` when the paused loop had no gate; otherwise what
    /// [`BudgetGate::tallies`](crate::budget::BudgetGate::tallies) read at
    /// the pause, counted into the resumed loop's gate whenever one is
    /// attached and again after that run's
    /// [`begin`](crate::budget::BudgetGate::begin) resets it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tallies: Option<crate::budget::BudgetTallies>,

    /// An ask still waiting for the host's answer, when one is pending.
    ///
    /// Always `None` from [`BareLoop::checkpoint`](crate::engine::BareLoop::checkpoint):
    /// a pause lands at a step boundary, where no ask is in flight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_ask: Option<DurableAsk>,

    /// Steering offered during the run and not yet drained into the
    /// machine.
    ///
    /// The slot's contents at the pause, drained by
    /// [`checkpoint`](crate::engine::BareLoop::checkpoint) so a resumed
    /// run receives each message exactly once: at its first turn
    /// boundary, where the slot's own drain would have landed them.
    /// Steering an earlier checkpoint carried and still undelivered comes
    /// first, so a loop paused again before that boundary hands it on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steering_leftovers: Vec<crate::message::Message>,

    /// The usage anchor at the pause, when one was set.
    ///
    /// Restored onto the resumed loop, so its first context estimate is
    /// anchored as the paused run's last one was — kept while the
    /// advertised tool surface is the one the paused loop last sent, and
    /// dropped at the first turn when the checkpoint carried steering, whose
    /// injection re-measures the context as it would have in the paused run.
    /// Crate-private: the anchor is an engine detail, carried for the
    /// resume and not for the host.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) anchor: Option<crate::engine::bare::UsageAnchor>,

    /// The estimate calibration at the pause.
    ///
    /// Restored onto the resumed loop, so its estimates continue the
    /// correction the paused run had learned. Crate-private for the same
    /// reason as the anchor.
    pub(crate) calibration: crate::engine::bare::EstimateCalibration,

    /// The tool surface the paused loop last advertised, when it
    /// advertised one.
    ///
    /// Restored onto the resumed loop, so its first prepared turn compares
    /// the advertised surface against the one the paused run sent and
    /// keeps the restored anchor when the tools are the same.
    /// Crate-private like the anchor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) last_advertised_surface: Option<String>,
}

impl Checkpoint {
    /// The checkpoint as a build that predates provider events reads it.
    ///
    /// A checkpoint is the message format, so one that carries a
    /// [`ProviderEvent`](crate::message::MessagePart::ProviderEvent) part —
    /// in the machine's history, in its pending buffer, in a result slot an
    /// open tool phase has answered, in a pending call's preresolved result,
    /// or in the steering leftovers — reads only with the crate version that
    /// knows that part, and an older binary refuses the whole file before it
    /// can resume anything. A host handing parked work to such a worker takes
    /// this downgrade: every provider-event part goes, a message left with no
    /// parts goes with it, and what measured the conversation before the
    /// rewrite goes too — the recorded turn starts and the run record's
    /// `history_end`, since no length recorded before the rewrite names a
    /// boundary of the conversation after it, and the usage anchor, whose
    /// input figure floors a resumed run's context estimate at a request
    /// that no longer exists, so the run estimates from what is left.
    /// Everything else rides as it stands: the parked step, the session, the
    /// run's turns, the budget tallies, the ask, and the tool surface the
    /// paused loop last advertised.
    ///
    /// What it costs is real — a server-tool turn's blocks are gone, so the
    /// provider a resumed run speaks to sees a conversation without them —
    /// which is why the writer does not apply it on its own: the host that
    /// hands the file to an older worker decides to, and the host that keeps
    /// its checkpoints on one version never calls this.
    ///
    /// Answers the downgraded copy with the number of parts removed; a
    /// checkpoint carrying none comes back as a plain clone with zero, and
    /// the original is left as it was either way.
    #[must_use]
    pub fn without_provider_events(&self) -> (Self, usize) {
        let mut downgraded = self.clone();
        let removed = downgraded.machine.strip_provider_events().saturating_add(
            super::machine::drop_provider_events(&mut downgraded.steering_leftovers).parts,
        );
        if removed > 0 {
            downgraded.run.history_end = None;
            downgraded.anchor = None;
        }
        (downgraded, removed)
    }
}

/// An ask still waiting for the host when the run paused, in the form a
/// checkpoint carries it.
///
/// The ask's identity, the call it concerns, the schema an answer must
/// satisfy, and the policy named for a timeout. No engine path constructs
/// one — [`Checkpoint::pending_ask`] is always `None`, because a pause
/// lands at a step boundary, where no ask is in flight — so the type is
/// the shape a checkpoint carries an ask in, filled in by a host that
/// stores the ask it was still waiting on.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DurableAsk {
    /// The ask's id, as the host saw it.
    ///
    /// Carried so a checkpoint that holds an ask names the one the host
    /// was shown.
    pub id: Uuid,

    /// The tool call the ask is about.
    ///
    /// Carried whole, with its id, name, and input.
    pub call: ToolCall,

    /// The JSON schema an answer must satisfy.
    ///
    /// Verbatim from the original ask; validated when the answer arrives,
    /// never here.
    pub response_schema: serde_json::Value,

    /// The policy the ask was parked under, carried as a record.
    ///
    /// Carried verbatim; [`AskTimeoutPolicy`] says what each name means.
    /// A resumed run does not read it — the policy a run is settled by is
    /// the one its own `LoopManagers::ask_timeout_policy` carries — so a
    /// host that wants the resumed run to keep the stored
    /// choice configures it there, and this field is what the paused run
    /// was settled by.
    pub on_timeout: AskTimeoutPolicy,
}

/// What a run does with an ask whose deadline passes unanswered.
///
/// Carried on a [`DurableAsk`] and read by the engine at an expiry, from
/// [`ask_timeout_policy`](crate::managers::LoopManagers::ask_timeout_policy):
/// the run refuses the call with the `AskExpired` verdict and the model
/// is told ([`Deny`](Self::Deny), the default), refuses it as skipped so
/// the turn carries on ([`Skip`](Self::Skip)), or stops with
/// [`LoopError::UserInputRequired`](crate::error::LoopError::UserInputRequired)
/// ([`Fail`](Self::Fail)). An answer that arrives in time is unaffected.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AskTimeoutPolicy {
    /// Deny the call: the tool call is refused and the model is told so.
    ///
    /// The default, and what every timed-out ask gets.
    #[default]
    Deny,

    /// Deny the call as skipped and let the turn continue.
    ///
    /// The call is refused with the same `AskExpired` verdict, and the
    /// model is handed the refusal as a result that is not an error, so a
    /// turn that only needed the lookup it may skip carries on instead of
    /// reacting to a failure.
    Skip,

    /// Fail the run with `LoopError::UserInputRequired`.
    ///
    /// For a host whose run cannot proceed without the answer: the expiry
    /// stops the run with the typed error, whose message names the tool
    /// the unanswered ask was about, and the refusal record is emitted
    /// before the run ends.
    Fail,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::bare::EstimateCalibration;
    use crate::engine::core::RunConfig;
    use crate::message::Message;

    fn parked_machine() -> LoopMachine {
        let mut machine = LoopMachine::from_history(Vec::new());
        machine.accept_input("look it up");
        assert!(machine.park(), "the fixture parks a machine between steps");
        machine
    }

    #[test]
    fn a_checkpoint_round_trips_through_serde() {
        let ask_id = Uuid::new_v4();
        let checkpoint = Checkpoint {
            machine: parked_machine(),
            session_id: Uuid::new_v4(),
            run: Run::new("look it up", &RunConfig::default()),
            budget_tallies: Some(crate::budget::BudgetTallies {
                spent_tokens: 120,
                spent_usd_micro: 3,
                turns: 1,
                unpriced_usd: true,
            }),
            pending_ask: Some(DurableAsk {
                id: ask_id,
                call: ToolCall {
                    id: "call_1".into(),
                    tool: "deploy".into(),
                    input: serde_json::json!({ "target": "/prod" }),
                },
                response_schema: serde_json::json!({
                    "type": "object",
                    "properties": { "approve": { "type": "boolean" } }
                }),
                on_timeout: AskTimeoutPolicy::Skip,
            }),
            steering_leftovers: vec![Message::user("the file is generated")],
            anchor: None,
            calibration: EstimateCalibration::identity(),
            last_advertised_surface: Some(r#"[{"tool":"lookup"}]"#.into()),
        };
        let json = serde_json::to_string(&checkpoint).expect("serializes");
        let back: Checkpoint = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back.run.input, "look it up");
        assert_eq!(back.budget_tallies.map(|t| t.spent_tokens), Some(120));
        assert_eq!(
            back.budget_tallies.map(|t| t.unpriced_usd),
            Some(true),
            "the unpriced-spend refusal latch survives the round trip"
        );
        assert_eq!(
            back.steering_leftovers.len(),
            1,
            "undrained steering survives the round trip"
        );
        assert_eq!(
            serde_json::to_value(&back.calibration).expect("calibration serializes"),
            serde_json::to_value(&checkpoint.calibration).expect("calibration serializes"),
            "the calibration survives the round trip"
        );
        assert_eq!(
            back.last_advertised_surface.as_deref(),
            Some(r#"[{"tool":"lookup"}]"#),
            "the advertised surface survives the round trip"
        );
        assert!(
            back.machine.is_paused(),
            "the parked machine round-trips parked"
        );
        assert!(json.contains("\"spent_tokens\":120"));
        let ask = back.pending_ask.expect("the pending ask round-trips");
        assert_eq!(ask.id, ask_id, "under the id the host was shown");
        assert_eq!(ask.call.tool, "deploy");
        assert_eq!(
            ask.call.input,
            serde_json::json!({ "target": "/prod" }),
            "the call it is about survives whole"
        );
        assert_eq!(
            ask.on_timeout,
            AskTimeoutPolicy::Skip,
            "and the policy it was parked under"
        );
        assert_eq!(
            ask.response_schema["properties"]["approve"]["type"], "boolean",
            "the answer schema rides verbatim"
        );
    }

    #[test]
    fn a_downgraded_checkpoint_carries_no_provider_events() {
        // A checkpoint is the message format: one carrying a provider event
        // cannot be read by a build that predates the part, so a host handing
        // parked work to that worker downgrades it first. Every event part
        // goes, a message that held only events goes with it, and the
        // addresses that named the conversation are cleared with them.
        let event = crate::message::MessagePart::provider_event(
            "anthropic",
            "server_tool_use",
            serde_json::json!({ "type": "server_tool_use", "id": "srvtoolu_1" }),
        );
        let with_event = || {
            Message::new(
                crate::message::Role::Assistant,
                vec![
                    crate::message::MessagePart::text("the answer"),
                    event.clone(),
                ],
            )
        };
        let mut machine = LoopMachine::from_history(vec![
            Message::user("look it up"),
            with_event(),
            Message::new(crate::message::Role::Assistant, vec![event.clone()]),
        ]);
        machine.accept_input("and then what");
        let _ = machine.next_step(crate::engine::core::MachinePolicy {
            max_turns: 5,
            context_window: 1_000,
            compact_threshold: 200,
            auto_compact: false,
        });
        assert!(
            machine.history_len_at_turn(0).is_some(),
            "the fixture records where the turn began"
        );
        assert!(machine.park(), "the fixture parks a machine between steps");
        let mut run = Run::new("look it up", &RunConfig::default());
        run.history_end = Some(3);
        let checkpoint = Checkpoint {
            machine,
            session_id: Uuid::new_v4(),
            run,
            budget_tallies: None,
            pending_ask: None,
            steering_leftovers: vec![
                Message::user("the file is generated"),
                Message::new(crate::message::Role::User, vec![event.clone()]),
            ],
            anchor: None,
            calibration: EstimateCalibration::identity(),
            last_advertised_surface: Some(r#"[{"tool":"lookup"}]"#.into()),
        };
        let original = serde_json::to_string(&checkpoint).expect("the checkpoint serializes");
        assert!(
            original.contains("provider_event"),
            "the fixture carries the part an older build cannot read"
        );

        let (downgraded, removed) = checkpoint.without_provider_events();
        assert_eq!(
            removed, 3,
            "two event parts in the history and one in the steering leftovers"
        );
        let json = serde_json::to_string(&downgraded).expect("the downgrade serializes");
        assert!(
            !json.contains("provider_event"),
            "nothing an older build cannot read is left: {json}"
        );
        let back: Checkpoint = serde_json::from_str(&json).expect("the downgrade reads back");
        assert_eq!(
            back.machine.history().len(),
            2,
            "the message that held only events went with them: {:?}",
            back.machine.history()
        );
        assert_eq!(
            back.machine.history()[1].text_content(),
            "the answer",
            "and the one that held text beside the event keeps its text"
        );
        assert!(
            back.machine.history_len_at_turn(0).is_none(),
            "the recorded turn start named a length the rewrite moved, so it is gone"
        );
        assert!(
            back.run.history_end.is_none(),
            "and so did the run's history end, which named the conversation before the rewrite"
        );
        assert_eq!(
            back.steering_leftovers.len(),
            1,
            "the leftover that was only an event went too"
        );
        assert_eq!(
            back.steering_leftovers[0].text_content(),
            "the file is generated",
            "and the guidance the paused run never heard rides on"
        );
        assert_eq!(
            back.last_advertised_surface.as_deref(),
            Some(r#"[{"tool":"lookup"}]"#),
            "the advertised surface rides as it stood"
        );
        assert_eq!(
            serde_json::to_string(&checkpoint).expect("the original still serializes"),
            original,
            "the checkpoint the downgrade was taken from is untouched"
        );
    }

    #[test]
    fn a_checkpoint_with_nothing_to_downgrade_comes_back_as_it_was() {
        // A checkpoint that carries no provider event has nothing for an
        // older build to refuse, so the downgrade hands the same artifact
        // back and says it removed nothing.
        let checkpoint = Checkpoint {
            machine: parked_machine(),
            session_id: Uuid::new_v4(),
            run: Run::new("look it up", &RunConfig::default()),
            budget_tallies: None,
            pending_ask: None,
            steering_leftovers: vec![Message::user("the file is generated")],
            anchor: None,
            calibration: EstimateCalibration::identity(),
            last_advertised_surface: None,
        };
        let (downgraded, removed) = checkpoint.without_provider_events();
        assert_eq!(removed, 0, "nothing was taken from it");
        assert_eq!(
            serde_json::to_string(&downgraded).expect("the downgrade serializes"),
            serde_json::to_string(&checkpoint).expect("the checkpoint serializes"),
            "and it reads exactly as the checkpoint did"
        );
    }

    #[test]
    fn a_checkpoint_without_a_pending_ask_omits_it_from_the_wire() {
        let checkpoint = Checkpoint {
            machine: parked_machine(),
            session_id: Uuid::new_v4(),
            run: Run::new("look it up", &RunConfig::default()),
            budget_tallies: None,
            pending_ask: None,
            steering_leftovers: Vec::new(),
            anchor: None,
            calibration: EstimateCalibration::identity(),
            last_advertised_surface: None,
        };
        let json = serde_json::to_string(&checkpoint).expect("serializes");
        assert!(
            !json.contains("\"pending_ask\""),
            "an absent ask is absent from the wire: {json}"
        );
    }

    #[test]
    fn a_checkpoint_written_without_the_optional_fields_still_deserializes() {
        let older = serde_json::json!({
            "machine": serde_json::to_value(parked_machine()).expect("machine serializes"),
            "session_id": Uuid::new_v4(),
            "run": serde_json::to_value(Run::new("look it up", &RunConfig::default()))
                .expect("run serializes"),
            "calibration": serde_json::to_value(EstimateCalibration::identity())
                .expect("calibration serializes"),
        });
        let back: Checkpoint = serde_json::from_value(older)
            .expect("a checkpoint written without the optional fields still reads");
        assert_eq!(back.budget_tallies, None, "no tallies is the default");
        assert!(back.pending_ask.is_none(), "no ask is the default");
        assert!(
            back.steering_leftovers.is_empty(),
            "no leftovers is the default"
        );
        assert!(back.anchor.is_none(), "no anchor is the default");
        assert!(
            back.last_advertised_surface.is_none(),
            "no advertised surface is the default"
        );
        assert_eq!(
            back.run.paused_at, None,
            "a run record written without paused_at reads as unpaused"
        );
    }
}
