//! The LLM-turn driver arm — both streaming and non-streaming turn paths.
//!
//! This module owns everything that happens when the [`LoopMachine`] requests
//! a `CallLLM` step: building the request (history + contributors + system
//! prompt + tool schemas), driving the provider (streaming via
//! [`StreamHandler`](crate::stream::handler::StreamHandler), or non-streaming
//! via [`ApiClient::create_message_with_options`]), and recording the turn
//! outcome with the fallback manager + observers (via the `record_*` helpers
//! in the `emission` submodule).
//!
//! Both paths share [`build_turn_request`](BareLoop::build_turn_request) so the
//! request shape is defined exactly once, and both charge the document
//! check's metadata lookup against the request's wall-clock budget
//! (`RequestBudget`): the lookup's time comes out of the request's share,
//! never on top of it, so the two cannot run for twice the turn timeout.
//!
//! [`LoopMachine`]: crate::engine::core::LoopMachine

#[cfg(feature = "streaming")]
use super::Run;
use super::{ApiClient, BareLoop, LoopError, Message};
use crate::api::StreamRequest;
#[cfg(feature = "streaming")]
use crate::capabilities::StreamCapable;
use crate::capabilities::{Detectable, FallbackCapable};
use crate::detection::{ConvergenceAction, DetectedPattern};
use crate::message::{MessagePart, Role};
#[cfg(feature = "streaming")]
use crate::observer::{TextDeltaContext, ThinkingDeltaContext};
#[cfg(feature = "streaming")]
use crate::stream::handler::{HandlerEvent, StreamHandlerError};
#[cfg(feature = "streaming")]
use crate::stream::{StreamAccumulator, StreamEvent};
use crate::stream::{StreamStopReason, Usage};
#[cfg(feature = "streaming")]
use futures::StreamExt;

/// One served model turn, in the shape the run loop consumes.
///
/// Bundles what every turn path — streaming and non-streaming — hands
/// back to the driver: the assembled message, the provider-reported usage,
/// the model's stop reason, and whether the turn was served by the
/// non-streaming transport fallback (streaming exhausted its retry
/// ceiling and the handler's last-chance `create_message` produced the
/// answer). Field-named rather than a tuple so the call sites that read
/// it cannot transpose adjacent values.
pub(super) struct TurnServing {
    /// The assembled assistant message for this turn.
    ///
    /// Built by the streaming accumulator, or handed over verbatim by the
    /// non-streaming fallback response.
    pub(super) message: Message,

    /// Provider-reported token usage, when the provider sent any.
    ///
    /// `None` on providers that omit usage from the response shape.
    pub(super) usage: Option<Usage>,

    /// Why the model stopped producing output for this turn.
    ///
    /// The same value the turn's record holds in
    /// [`Turn::stop_reason`](crate::engine::core::Turn::stop_reason).
    pub(super) stop_reason: StreamStopReason,

    /// Whether the non-streaming transport fallback served this turn.
    ///
    /// `true` only on the handler's last-chance fallback path; counted by
    /// [`Run::transport_fallback_count`](crate::engine::core::Run::transport_fallback_count).
    pub(super) transport_fallback: bool,

    /// The request this turn was sent as.
    ///
    /// The conversation after the transient contributors and retrieved
    /// memory were folded in, the system prompt, the tool surface this turn
    /// advertised, and the options that shaped the call — carried so a turn
    /// the provider paused can hand a host the very request to continue
    /// with, rather than one rebuilt from current inputs, which may omit
    /// policy context or select another tool surface.
    pub(super) request: crate::api::SentRequest,
}

impl<C: ApiClient> BareLoop<C> {
    /// Select the tool schemas this turn's request advertises.
    ///
    /// The registry's full surface when no selector is configured —
    /// byte-identical to a selector-unaware loop — and the configured
    /// selector's choice otherwise, consulted with the run's opening
    /// prompt and the conversation the request carries: the transient
    /// messages leading the machine-owned history, the same ordered
    /// view [`build_turn_request`](Self::build_turn_request) sends
    /// pre-coalesce. The engine threads the result into both the
    /// outbound request and the window estimate, so the figure counts
    /// what the wire carries and a stateful selector cannot diverge
    /// between what was counted and what was sent. An empty selection
    /// or empty registry advertises nothing (the request omits the
    /// tools field).
    ///
    /// The choice narrates itself where it is decided:
    /// `loopctl.tools.selected` carries the selector's own name beside the
    /// count `loopctl.tools.advertised_count` reports, so a reader can tell
    /// "the selector chose narrowly" from "the registry is small".
    /// `selector="none"` identifies an unconfigured loop — the crate's
    /// built-ins name themselves and a host's own selector reports
    /// `"custom"`. The `loopctl.tools.schema_tokens` this records carries
    /// `direction="advertised"`, the outbound half of the schema-token pair;
    /// the arriving half is `direction="received"` at the registry seam.
    pub(super) async fn turn_tool_schemas(
        &self,
        turn: usize,
        transients: &[Message],
    ) -> Option<Vec<crate::tool::ToolSchema>> {
        let all = self.tools.all_schemas();
        if all.is_empty() {
            return None;
        }
        let mut selector_name = "none";
        let advertised = match (&self.tool_selector, &self.async_tool_selector) {
            (None, None) => all,
            (Some(selector), _) => {
                selector_name = selector.name();
                let view = self.selection_view(turn, transients);
                selector.select(&view.context(), &all)
            }
            (_, Some(selector)) => {
                selector_name = selector.name();
                let view = self.selection_view(turn, transients);
                let cancelled = std::sync::Arc::clone(&self.cancelled);
                let context = view.context();
                let selection = selector.select(&context, &all);
                tokio::select! {
                    biased;
                    () = cancelled.notified() => all.clone(),
                    advertised = selection => advertised,
                }
            }
        };
        tracing::debug!(
            target: "loopctl::metrics",
            metric = "loopctl.tools.selected",
            selector = selector_name,
            "this turn's advertised surface was chosen"
        );
        tracing::debug!(
            target: "loopctl::metrics",
            metric = "loopctl.tools.advertised_count",
            selector = selector_name,
            value = i64::try_from(advertised.len()).unwrap_or(i64::MAX),
            "schemas this turn's request advertises"
        );
        tracing::debug!(
            target: "loopctl::metrics",
            metric = "loopctl.tools.schema_tokens",
            direction = "advertised",
            schema_tokens =
                i64::try_from(crate::tool::ToolSchema::estimate_tokens(&advertised)).unwrap_or(i64::MAX),
            "estimated schema tokens this turn advertises"
        );
        (!advertised.is_empty()).then_some(advertised)
    }

    /// The owned view a selection context borrows from.
    ///
    /// One constructor for both selector traits: transients leading
    /// the machine-owned history, the run's opening prompt as the
    /// query.
    fn selection_view(&self, turn: usize, transients: &[Message]) -> TurnSelectionView {
        let mut conversation = transients.to_vec();
        conversation.extend(self.machine.full_history());
        let prompt = self
            .session
            .current_run()
            .map(|run| run.input.clone())
            .filter(|input| !input.is_empty());
        TurnSelectionView {
            turn,
            conversation,
            prompt,
        }
    }

    /// Refuse a request that carries a document for a model whose stated
    /// input modalities leave documents out.
    ///
    /// A pinned document rides every turn through the consolidated
    /// attachment message, so the check runs on each build; it costs a
    /// scan of the request's parts — the transients, the committed
    /// history, and the pending messages steering injected — and asks
    /// the client for metadata only when a document is actually there.
    /// That lookup observes cancellation and is bounded by the turn
    /// timeout it shares with the request it guards: the time it spent
    /// is handed back to the caller, and the request it gates runs on
    /// what remains (`RequestBudget`), so a client that probes the wire
    /// for metadata cannot hold a turn for twice the timeout. Modalities the
    /// model never stated permit the request — unreported is not "text
    /// only" — and a wire that carries no document (Bedrock's two paths)
    /// then refuses the part by name; the three PDF-carrying wires send it.
    ///
    /// # Errors
    ///
    /// [`LoopError::InvalidInput`](crate::error::LoopError::InvalidInput)
    /// naming the model when the request carries a
    /// [`Document`](crate::message::MessagePart::Document) part and the
    /// model's metadata states input modalities without documents;
    /// [`LoopError::Cancelled`] when cancellation lands during the
    /// lookup; [`LoopError::Api`] when the lookup outlives the turn
    /// timeout.
    ///
    /// On success, returns the instant the lookup began, for the caller to
    /// anchor the request's deadline to — `None` when the request carries
    /// no document and no lookup ran, in which case the request keeps the
    /// handler's own timeout untouched.
    ///
    /// The turn paths book the lookup's failures like the request's own,
    /// on either path: a refusal and a cancellation are never a model
    /// failure, while a lookup that outlives the turn timeout is booked
    /// as one, exactly as a request that hangs is.
    pub(super) async fn refuse_unsupported_documents(
        &self,
        transients: &[Message],
        model: &str,
    ) -> Result<Option<tokio::time::Instant>, LoopError> {
        let carries_document = transients
            .iter()
            .chain(self.machine.history())
            .chain(self.machine.pending())
            .any(carries_document);
        if !carries_document {
            return Ok(None);
        }
        let timeout = self.turn_timeout();
        let started = tokio::time::Instant::now();
        let metadata = tokio::select! {
            biased;
            () = self.cancelled.notified() => return Err(LoopError::Cancelled),
            () = elapse_after(timeout) => {
                return Err(LoopError::Api(format!(
                    "model metadata for {model} timed out after {timeout:?}"
                )))
            }
            metadata = self.client.model_metadata(model) => metadata,
        };
        if metadata.input_modalities.is_some() && !metadata.accepts_documents() {
            return Err(LoopError::InvalidInput(format!(
                "model {model} does not accept document input; send the document's extracted text instead, as loopctl::loaders reads it"
            )));
        }
        Ok(Some(started))
    }

    /// The turn's options with the model the turn resolved named on them,
    /// for a client that can serve a named model.
    ///
    /// A client's default model is shared state another holder can switch
    /// between the moment the loop reads it and the moment the client
    /// builds the request: the handler may wait out a rate limit in
    /// between, and a transport fallback builds the request again from the
    /// same options. A request naming no model is built under whatever
    /// default the client holds then — so a turn could leave under one
    /// model while the snapshot the loop recorded names another, and a
    /// document cleared for one model could leave under a second. A client
    /// that honours a per-request model
    /// ([`supports_model_override`](crate::api::ApiClient::supports_model_override))
    /// is therefore handed the resolved model on every turn, document or
    /// not; one that does not keeps the request as it came, since the
    /// trait's defaults refuse a named model outright. A request that
    /// already names its model goes as it came.
    fn options_naming_the_resolved_model(
        &self,
        options: crate::structured::RequestOptions,
        served: &str,
    ) -> crate::structured::RequestOptions {
        if options.model.is_none() && self.client.supports_model_override() {
            options.with_model(served)
        } else {
            options
        }
    }

    /// Build the per-turn [`StreamRequest`] shared by both turn paths.
    ///
    /// Merges the transient contributor messages with the machine's full
    /// history, attaches the session system prompt and the current tool
    /// schemas, and coalesces adjacent text-only user messages (the
    /// `coalesce_adjacent_user_text` pass) so the request never carries
    /// consecutive user turns. Defined once here so the streaming and
    /// non-streaming paths cannot drift on request shape.
    pub(super) fn build_turn_request(
        &self,
        messages: Vec<Message>,
        tools: Option<Vec<crate::tool::ToolSchema>>,
    ) -> StreamRequest {
        let mut messages = messages;
        messages.extend(self.machine.full_history());
        let messages = coalesce_adjacent_user_text(messages);
        StreamRequest::new(messages)
            .with_system(self.session.config.system_prompt.clone())
            .with_tools(tools)
    }

    /// The single model the fallback manager resolves this turn's
    /// request to.
    ///
    /// While the breaker is closed this is the manager's primary
    /// (`None` when the manager is unconfigured, which leaves the
    /// request on the client's own model or the host's override,
    /// byte-identical to a loop without fallback — and also when a
    /// half-configured manager carries a chain but no primary: in
    /// `Primary` and `Recovering` such a manager yields to the client
    /// or host model the same way, while still owning routing while
    /// tripped). While tripped this
    /// is the active fallback model; during recovery, the primary. With
    /// a primary configured the resolution is exclusive: outbound
    /// requests, breaker bookkeeping, recovery probes, and observer
    /// contexts all derive from this one value, overriding any
    /// host-provided per-request model. Note the corollary: a manager
    /// whose primary differs from the client's own model silently
    /// reroutes every request to the primary — configure the manager
    /// for the model the client actually serves.
    /// # Errors
    ///
    /// Returns [`LockPoisoned`](crate::error::LoopError::LockPoisoned) when the fallback state lock is poisoned.
    pub(super) fn routed_model(&self) -> Result<Option<String>, LoopError> {
        let manager = self.managers.fallback();
        match manager.state()? {
            crate::fallback::FallbackState::Primary => manager.original_model(),
            _ => manager.active_model(),
        }
    }

    /// The request options for this turn with the fallback routing applied.
    ///
    /// Applies [`routed_model`](Self::routed_model) as the per-request
    /// model override; anything the host set on `request_options` passes
    /// through untouched when no manager is configured.
    /// # Errors
    ///
    /// Returns [`LockPoisoned`](crate::error::LoopError::LockPoisoned) when the fallback state lock is poisoned.
    fn turn_request_options(&self) -> Result<crate::structured::RequestOptions, LoopError> {
        self.effective_request_options()
    }

    /// The request options for this turn with the fallback routing applied.
    ///
    /// Applies [`routed_model`](Self::routed_model) as the per-request
    /// model override over whatever the host set on `request_options`;
    /// this is the exact option set the request carries.
    ///
    /// # Errors
    ///
    /// Returns [`LockPoisoned`](crate::error::LoopError::LockPoisoned) when the fallback state lock is poisoned.
    pub(super) fn effective_request_options(
        &self,
    ) -> Result<crate::structured::RequestOptions, LoopError> {
        let mut options = self.request_options.clone();
        if let Some(model) = self.routed_model()? {
            options.model = Some(model);
        }
        Ok(options)
    }

    /// The model this turn's request will actually serve.
    ///
    /// The host's `request_options` model override when set, otherwise
    /// the fallback routing's resolution, otherwise the client's own
    /// model — the value [`turn_request_options`](Self::turn_request_options)
    /// stamps onto the request and the turn span. Usage accounting,
    /// pricing, and the usage anchor all read this figure, so they name
    /// the model the wire carries rather than the client default.
    ///
    /// # Errors
    ///
    /// Returns [`LockPoisoned`](crate::error::LoopError::LockPoisoned) when the fallback state lock is poisoned.
    pub(super) fn effective_request_model(&self) -> Result<String, LoopError> {
        Ok(self
            .effective_request_options()?
            .model
            .unwrap_or_else(|| self.client.model()))
    }

    /// Fire [`on_model_switched`] when the routed model changed since the
    /// last request, and remember the current one.
    ///
    /// One mechanical signal for every cause of a model change — trip,
    /// chain advance, recovery — instead of observers piecing it together
    /// from breaker callbacks. No-op while no manager routes models.
    /// # Errors
    ///
    /// Returns [`LockPoisoned`](crate::error::LoopError::LockPoisoned) when the fallback state lock is poisoned.
    pub(super) fn note_routed_model(&mut self) -> Result<(), LoopError> {
        let served = self.routed_or_client_model()?;
        if self
            .last_routed_model
            .as_ref()
            .is_some_and(|m| *m != served)
        {
            let from = self.last_routed_model.clone().unwrap_or(served.clone());
            self.anchor = None;
            self.managers
                .observers()
                .on_model_switched(&crate::observer::ModelSwitchedContext {
                    from,
                    to: served.clone(),
                });
        }
        self.last_routed_model = Some(served);
        Ok(())
    }

    /// Dispatch one LLM turn according to [`turn_mode`](BareLoop::turn_mode).
    ///
    /// Single entry point for the run loop's `CallLLM` arm. Guards the
    /// already-cancelled case once here so neither turn path polls its
    /// provider future on a dead run.
    /// The model the turn is served under is resolved once, here — the
    /// request's own override or the client's default as this moment reads
    /// it — and that one name goes three ways: onto the turn span, onto the
    /// options the client is handed, and onto the snapshot a paused turn
    /// reports. A client's default is shared state another holder can
    /// switch, so reading it again per consumer is how a span, a request and
    /// a snapshot come to disagree; this is the one read.
    ///
    /// # Errors
    ///
    /// Returns [`LoopError::Cancelled`] if the run is already cancelled,
    /// and [`LoopError::PausedTurn`] — carrying the response the turn
    /// assembled and the usage the provider billed for it — when the
    /// provider ended the turn with [`StreamStopReason::PauseTurn`]
    /// (see [`paused_turn_error`](Self::paused_turn_error)); otherwise
    /// propagates the selected turn path's error.
    pub(super) async fn do_turn(
        &mut self,
        turn: usize,
        messages: Vec<Message>,
        tools: Option<Vec<crate::tool::ToolSchema>>,
    ) -> Result<TurnServing, LoopError> {
        if self.cancelled.is_cancelled() {
            return Err(LoopError::Cancelled);
        }
        self.check_budget_before_request(turn)?;
        let options = self.turn_request_options()?;
        let model = options.model.clone().unwrap_or_else(|| self.client.model());
        crate::tracing_spans::record_turn_model(&model);
        let served = match self.turn_mode {
            #[cfg(feature = "streaming")]
            super::TurnMode::Streaming => {
                self.do_stream(turn, messages, tools, options, &model)
                    .await?
            }
            super::TurnMode::NonStreaming => {
                self.do_create_message(turn, messages, tools, options, &model)
                    .await?
            }
        };
        if served.stop_reason == crate::stream::StreamStopReason::PauseTurn {
            return Err(Self::paused_turn_error(served));
        }
        Ok(served)
    }

    /// Consult the budget gate before the turn's model request is sent.
    ///
    /// The soft crossings of this check notify observers once per
    /// dimension per run; a hard crossing refuses the request before
    /// it leaves — the deny record rides the gate-decision trail and
    /// the turn fails with [`LoopError::BudgetExhausted`]. No gate
    /// configured is a no-op, the additive default.
    ///
    /// # Errors
    ///
    /// Returns [`LoopError::BudgetExhausted`] when a hard line is
    /// crossed, carrying the dimension and the numbers.
    fn check_budget_before_request(&self, turn: usize) -> Result<(), LoopError> {
        let Some(gate) = self.budget_gate.as_ref() else {
            return Ok(());
        };
        let elapsed = self
            .budget_run_started
            .map_or_default(|started| self.managers.clock().elapsed_since(started));
        let (warns, crossing) = gate.pre_request(elapsed);
        for warn in warns {
            self.managers
                .observers()
                .on_budget_warn(&crate::observer::BudgetWarnContext {
                    dimension: warn.dimension,
                    spent: warn.spent,
                    limit: warn.limit,
                });
        }
        if let Some(crate::budget::HardCrossing {
            dimension,
            spent,
            limit,
        }) = crossing
        {
            let decision = crate::tool::permission::GateDecision::new(
                "model_request",
                crate::tool::permission::GateVerdict::Deny,
                "budget.hard",
                crate::tool::permission::GateRuleSource::Middleware,
            )
            .with_reason(format!(
                "{dimension} budget exhausted: spent {spent} of {limit}"
            ));
            self.notify_gate_decision(turn, "", decision);
            return Err(LoopError::BudgetExhausted {
                dimension,
                spent,
                limit,
            });
        }
        Ok(())
    }

    /// Request one assistant response via the non-streaming API.
    ///
    /// Builds the request via [`build_turn_request`](Self::build_turn_request),
    /// then calls [`ApiClient::create_message_with_options`] and races it
    /// against both [`CancelSignal::notified`](crate::cancel::CancelSignal::notified)
    /// and the configured total-stream timeout, less whatever the metadata
    /// lookup ahead of the request spent of it. The timeout reuses
    /// [`StreamTimeoutConfig::total_stream_timeout`] so both turn paths share one
    /// wall-clock budget; the streaming path enforces it inside `StreamHandler`
    /// (and, when a lookup spent part of it, at the engine too — see
    /// [`stream_turn`](Self::stream_turn)), this path enforces it here.
    /// Records success/failure via the shared
    /// `record_*` helpers.
    ///
    /// # Errors
    ///
    /// Returns [`LoopError::Cancelled`] if cancellation wins the `select!`;
    /// [`LoopError::Api`] with a timeout message if the deadline elapses;
    /// otherwise the provider error mapped to [`LoopError::Api`].
    async fn do_create_message(
        &mut self,
        turn: usize,
        messages: Vec<Message>,
        tools: Option<Vec<crate::tool::ToolSchema>>,
        options: crate::structured::RequestOptions,
        served: &str,
    ) -> Result<TurnServing, LoopError> {
        let lookup = match self.refuse_unsupported_documents(&messages, served).await {
            Ok(lookup) => lookup,
            Err(error) => return Err(self.record_turn_failure(turn, error, served)),
        };
        let options = self.options_naming_the_resolved_model(options, served);
        let request = self.build_turn_request(messages, tools);
        let carried = options.clone();
        let budget = RequestBudget::after_lookup(lookup, self.turn_timeout());
        if budget.exhausted() {
            let error = budget.expired_unless_cancelled(&self.cancelled);
            return Err(self.record_turn_failure(turn, error, served));
        }
        let cancel = std::sync::Arc::clone(&self.cancelled);
        let pause = std::sync::Arc::clone(&self.pause);
        let client = &self.client;
        let result = tokio::select! {
            biased;
            () = cancel.notified() => Err(LoopError::Cancelled),
            () = pause.notified() => Err(LoopError::Cancelled),
            () = elapse_after(budget.remaining()) => Err(budget.expired()),
            res = client.create_message_with_options(&request, options) => {
                res.map_err(|e| LoopError::Api(e.to_string()))
            }
        };
        note_pause_cut(
            &self.paused_mid_turn,
            self.is_cancelled(),
            &self.pause,
            result.as_ref().err(),
        );
        match result {
            Ok(response) => {
                if let Err(error) =
                    self.guard_completed_response(&response.message, response.usage.as_ref())
                {
                    self.observe_attempt_usage(response.usage.as_ref(), served);
                    return Err(self.record_turn_failure(turn, error, served));
                }
                self.record_turn_success(turn, response.usage.as_ref(), served)?;
                Ok(TurnServing {
                    message: response.message,
                    usage: response.usage,
                    stop_reason: response.stop_reason,
                    transport_fallback: false,
                    request: crate::api::SentRequest::new(request, &carried, served),
                })
            }
            Err(e) => Err(self.record_turn_failure(turn, e, served)),
        }
    }

    /// Stream one assistant response via the [`StreamHandler`] and apply
    /// post-stream bookkeeping.
    ///
    /// Delegates the actual streaming to [`stream_turn`](Self::stream_turn),
    /// then records success/failure via the shared `record_*` helpers.
    ///
    /// # Errors
    ///
    /// Propagates whatever [`stream_turn`](Self::stream_turn) returns.
    #[cfg(feature = "streaming")]
    async fn do_stream(
        &mut self,
        turn: usize,
        messages: Vec<Message>,
        tools: Option<Vec<crate::tool::ToolSchema>>,
        options: crate::structured::RequestOptions,
        served: &str,
    ) -> Result<TurnServing, LoopError> {
        match self.stream_turn(messages, tools, options, served).await {
            Ok(serving) => {
                if serving.transport_fallback {
                    self.notify_transport_fallback(turn, serving.stop_reason);
                }
                self.record_turn_success(turn, serving.usage.as_ref(), served)?;
                Ok(serving)
            }
            Err(e) => {
                if let LoopError::RepetitionDetected {
                    usage: Some(rejected),
                    ..
                } = &e
                {
                    self.observe_attempt_usage(Some(rejected), served);
                }
                Err(self.record_turn_failure(turn, e, served))
            }
        }
    }

    /// Stream one turn from the API, accumulating the response.
    ///
    /// Always routes through a [`StreamHandler`](crate::stream::handler::StreamHandler)
    /// — when none is installed, the managers' own passthrough-shaped
    /// fallback handler serves, carrying the bundle's repetition-guard
    /// knobs (no retries, no timeouts, no transport fallback).
    ///
    /// The handler bounds the stream by its own `total_stream_timeout`,
    /// which starts when the stream does. A metadata lookup that spent
    /// part of the turn's budget first is charged here instead: the stream
    /// is then also raced against the deadline the lookup left
    /// (`RequestBudget`), so both turn paths spend one budget per turn.
    ///
    /// # Errors
    ///
    /// Returns [`LoopError::Api`] when any stream event is an error or the
    /// turn's budget — the metadata lookup's spend included — runs out
    /// before the stream does, and [`LoopError::Cancelled`] when the
    /// handler's cancel-aware path fires.
    #[cfg(feature = "streaming")]
    pub(super) async fn stream_turn(
        &self,
        messages: Vec<Message>,
        tools: Option<Vec<crate::tool::ToolSchema>>,
        options: crate::structured::RequestOptions,
        served: &str,
    ) -> Result<TurnServing, LoopError> {
        let handler = self.managers.stream_handler();
        let lookup = self.refuse_unsupported_documents(&messages, served).await?;
        let options = self.options_naming_the_resolved_model(options, served);
        let request = self.build_turn_request(messages, tools);
        let carried = options.clone();
        let mut stream = handler.stream_turn(&*self.client, &request, options, &self.cancelled);
        let budget = RequestBudget::after_lookup(lookup, self.turn_timeout());
        if budget.exhausted() {
            return Err(budget.expired_unless_cancelled(&self.cancelled));
        }
        let deadline = budget.deadline();

        let mut accumulator = StreamAccumulator::new();
        let mut stop_reason = StreamStopReason::EndTurn;
        let mut attempt = 1usize;
        let mut partial_text_bytes: u64 = 0;

        loop {
            let next =
                next_before_deadline(&mut stream, deadline, budget, &self.cancelled, &self.pause)
                    .await;
            let Some(result) = (match next {
                Ok(next) => next,
                Err(error) => {
                    note_pause_cut(
                        &self.paused_mid_turn,
                        self.is_cancelled(),
                        &self.pause,
                        Some(&error),
                    );
                    return Err(error);
                }
            }) else {
                break;
            };
            let item = match result {
                Ok(item) => item,
                Err(error) => {
                    if let StreamHandlerError::StreamFailed(
                        crate::stream::handler::StreamOutcome::RepetitionDetected {
                            period_bytes,
                            repeats,
                            has_partial_data,
                            ..
                        },
                    ) = &error
                    {
                        let partial = Self::repetition_event_partial_bytes(
                            *has_partial_data,
                            partial_text_bytes,
                        );
                        self.notify_repetition_detected(*period_bytes, *repeats, partial);
                    }
                    return Err(Self::map_handler_error(error));
                }
            };
            match item {
                HandlerEvent::Stream(ev) => {
                    let dispatched =
                        self.dispatch_stream_event(&ev, &mut accumulator, &mut stop_reason)?;
                    partial_text_bytes = partial_text_bytes.saturating_add(dispatched);
                }
                HandlerEvent::AttemptReset { cause } => {
                    accumulator = StreamAccumulator::new();
                    stop_reason = StreamStopReason::EndTurn;
                    attempt = attempt.saturating_add(1);
                    partial_text_bytes = 0;
                    self.notify_attempt_reset(attempt, cause);
                }
                HandlerEvent::Fallback {
                    message,
                    stop_reason: fallback_stop_reason,
                    usage: fallback_usage,
                } => {
                    return Ok(TurnServing {
                        message,
                        usage: fallback_usage,
                        stop_reason: fallback_stop_reason,
                        transport_fallback: true,
                        request: crate::api::SentRequest::new(request.clone(), &carried, served),
                    });
                }
            }
        }

        let usage = accumulator.usage().copied();
        drop(stream);
        Ok(TurnServing {
            message: accumulator.build(),
            usage,
            stop_reason,
            transport_fallback: false,
            request: crate::api::SentRequest::new(request, &carried, served),
        })
    }

    /// Dispatch one stream event: fire per-delta observer callbacks
    /// (`on_text_delta`, `on_thinking_delta`) and the `text_streamer`, extract
    /// the stop reason, then fold the event into the accumulator. Returns
    /// the text and thinking bytes the event carried — the repetition
    /// guard's partial-text accounting.
    ///
    /// # Errors
    ///
    /// Returns [`LoopError::Api`] if the event cannot be accumulated.
    #[cfg(feature = "streaming")]
    fn dispatch_stream_event(
        &self,
        event: &StreamEvent,
        accumulator: &mut StreamAccumulator,
        stop_reason: &mut StreamStopReason,
    ) -> Result<u64, LoopError> {
        let mut dispatched_bytes: usize = 0;
        if let StreamEvent::IndexedDelta(d) = event
            && let crate::stream::DeltaPart::Text { text } = &d.delta
        {
            dispatched_bytes = dispatched_bytes.saturating_add(text.len());
            if let Some(streamer) = &self.text_streamer {
                streamer(text.as_str());
            }
            self.managers.observers().on_text_delta(&TextDeltaContext {
                turn: self.session.current_run().map_or(0, Run::turn_count),
                delta: text.clone(),
            });
        }
        if let StreamEvent::IndexedDelta(d) = event
            && let crate::stream::DeltaPart::Thinking { text, .. } = &d.delta
        {
            dispatched_bytes = dispatched_bytes.saturating_add(text.len());
            self.managers
                .observers()
                .on_thinking_delta(&ThinkingDeltaContext {
                    turn: self.session.current_run().map_or(0, Run::turn_count),
                    delta: text.clone(),
                });
        }
        if let StreamEvent::MessageDelta(d) = event
            && let Some(reason_str) = &d.delta.stop_reason
        {
            *stop_reason = StreamStopReason::from_api_str(reason_str).unwrap_or(*stop_reason);
        }
        accumulator
            .process(event)
            .map_err(|e| LoopError::Api(format!("stream accumulation error: {e}")))?;
        Ok(u64::try_from(dispatched_bytes).unwrap_or(u64::MAX))
    }
    /// Consult the detection manager and, if a pattern forced a hard stop,
    /// return the error for the driver loop to act on.
    ///
    /// Returns `None` when no pattern fired (the driver continues with tool
    /// extraction and dispatch), or `Some(err)` when detection aborted the
    /// session. Does **not** set the terminal state — the caller's single
    /// `set_error_state` call in the `run()` error path does that, matching
    /// every other handler error.
    pub(super) fn apply_loop_detection(
        &self,
        current_turn: usize,
        pattern: &DetectedPattern,
    ) -> Option<LoopError> {
        self.managers.notify_detected_pattern(pattern, current_turn);
        self.decide_detected_pattern(pattern)
    }

    /// Decide whether a detected pattern warrants aborting the loop.
    ///
    /// Reads the detection config (`stop_threshold`, `on_converge`) to
    /// determine if the pattern is severe enough to halt. Returns
    /// `Some(LoopError)` to abort, `None` to continue. A loop hard-stop
    /// consumes the pattern: the detector's window is cleared on the
    /// way out, so the run's failure does not block the next run's
    /// first dispatch with stale repetitions (a `stop_threshold` of 0
    /// disables hard stops entirely, mirroring the detector's own
    /// rule).
    pub(super) fn decide_detected_pattern(&self, pattern: &DetectedPattern) -> Option<LoopError> {
        let config = self.managers.detection().config();
        match pattern {
            DetectedPattern::NoPattern => None,
            DetectedPattern::LoopDetected {
                repetitions,
                pattern_description,
            } => {
                if self
                    .managers
                    .detection()
                    .loop_detector()
                    .check_loop()
                    .should_stop
                {
                    tracing::error!(
                        repetitions,
                        pattern = %pattern_description,
                        "stopping agent: loop threshold exceeded"
                    );
                    self.managers.detection().loop_detector().clear();
                    Some(LoopError::LoopDetected {
                        message: format!("{pattern_description} repeated {repetitions} times"),
                    })
                } else {
                    None
                }
            }
            DetectedPattern::ConvergenceDetected { .. } => match config.on_converge {
                ConvergenceAction::Stop => Some(LoopError::LoopDetected {
                    message: "agent stopped: convergence detected".into(),
                }),
                ConvergenceAction::AskUser => Some(LoopError::UserInputRequired {
                    message: "convergence detected, user input needed".into(),
                }),
                ConvergenceAction::Warn
                | ConvergenceAction::Compact
                | ConvergenceAction::SwitchPhase => None,
            },
        }
    }

    /// The partial-text figure the repetition event reports for a
    /// verdict.
    ///
    /// The verdict's own `has_partial_data` flag is the honest gate: a
    /// live abort with dispatched bytes reports the stream tally, and a
    /// verdict without partial data — the completed non-streaming
    /// fallback, whose per-delta observers never fired, whether or not
    /// the refused response carried a usage report — reports zero,
    /// because the streaming tally belongs to a dead attempt and the
    /// refused completion is the generation the verdict describes.
    #[cfg(feature = "streaming")]
    fn repetition_event_partial_bytes(has_partial_data: bool, dispatched: u64) -> u64 {
        if has_partial_data { dispatched } else { 0 }
    }

    /// Map a [`StreamHandlerError`] to a [`LoopError`].
    ///
    /// Preserves cancellation semantics —
    /// [`StreamHandlerError::Cancelled`] maps to [`LoopError::Cancelled`]
    /// and the repetition guard's verdict maps to the typed
    /// [`LoopError::RepetitionDetected`]. All other variants map to
    /// [`LoopError::Api`] with a descriptive message.
    #[cfg(feature = "streaming")]
    pub(super) fn map_handler_error(error: StreamHandlerError) -> LoopError {
        match error {
            StreamHandlerError::Cancelled => LoopError::Cancelled,
            StreamHandlerError::Poisoned(what) => LoopError::LockPoisoned {
                what: what.to_string(),
            },
            StreamHandlerError::InitFailed(outcome) => {
                LoopError::Api(format!("stream failed before completing: {outcome}"))
            }
            StreamHandlerError::StreamFailed(
                crate::stream::handler::StreamOutcome::RepetitionDetected {
                    period_bytes,
                    repeats,
                    usage,
                    ..
                },
            ) => LoopError::RepetitionDetected {
                period_bytes: u64::try_from(period_bytes).unwrap_or(u64::MAX),
                repeats: u64::try_from(repeats).unwrap_or(u64::MAX),
                usage,
            },
            StreamHandlerError::StreamFailed(outcome) => {
                LoopError::Api(format!("stream failed: {outcome}"))
            }
            StreamHandlerError::FallbackFailed {
                stream_outcome,
                fallback_error,
            } => LoopError::Api(format!(
                "stream ({stream_outcome}) and fallback failed: {fallback_error}"
            )),
            StreamHandlerError::RateLimitEscalation {
                attempts,
                retry_after,
            } => LoopError::RateLimitEscalation {
                attempts,
                retry_after,
            },
        }
    }

    /// Run the repetition guard over a completed non-streaming response.
    ///
    /// The non-streaming turn's share of the guard, always compiled:
    /// the completed assistant text (both lanes concatenated) runs
    /// through the same detector the streaming paths carry in the
    /// [`StreamHandler`](crate::stream::handler::StreamHandler),
    /// before the turn is recorded or committed — so a degenerate
    /// completion fails the turn with the typed
    /// [`LoopError::RepetitionDetected`] and fires
    /// [`on_repetition_detected`](crate::observer::LoopObserver::on_repetition_detected)
    /// exactly like a degenerate stream, in every build including the
    /// crate's default no-features shape where
    /// [`TurnMode::NonStreaming`](crate::engine::TurnMode::NonStreaming)
    /// is the only turn path. The managers' effective configuration
    /// (an installed handler's knobs adopted at install time, or the
    /// [`LoopManagers`](crate::managers::LoopManagers) knob) is the
    /// single source; a disarmed guard returns `Ok` without
    /// inspecting the message.
    ///
    /// # Errors
    ///
    /// Returns [`LoopError::RepetitionDetected`] when the completed
    /// text carries a verbatim repetition loop or a run of one
    /// character past the runaway line. The rejected attempt's usage
    /// report rides the error, so the failed turn's record can carry
    /// the real spend.
    fn guard_completed_response(
        &self,
        message: &Message,
        usage: Option<&Usage>,
    ) -> Result<(), LoopError> {
        let config = self.managers.repetition_guard();
        if !config.enabled {
            return Ok(());
        }
        let text = crate::stream::repetition::concat_lane_text(message);
        if let Some(hit) = crate::stream::repetition::detect_repetition(text.as_bytes(), config) {
            self.notify_repetition_detected(
                hit.period_bytes,
                hit.repeats,
                u64::try_from(text.len()).unwrap_or(u64::MAX),
            );
            return Err(LoopError::RepetitionDetected {
                period_bytes: u64::try_from(hit.period_bytes).unwrap_or(u64::MAX),
                repeats: u64::try_from(hit.repeats).unwrap_or(u64::MAX),
                usage: usage.copied(),
            });
        }
        Ok(())
    }
}

/// The owned view a turn's [`SelectionContext`](crate::tool::SelectionContext)
/// borrows from.
///
/// Holds the conversation (transients leading history) and the run's
/// opening prompt so the context handed to either selector trait
/// borrows something with a place to live.
struct TurnSelectionView {
    /// The turn the selection is for.
    ///
    /// Passed straight into the context so depth-adapting selectors
    /// can read it.
    turn: usize,

    /// The conversation the request carries.
    ///
    /// Transients leading the machine-owned history — the same
    /// ordered view the request sends, pre-coalesce.
    conversation: Vec<Message>,

    /// The run's opening prompt, when input was given.
    ///
    /// The selection query on every turn; `None` on a promptless
    /// turn, where a fail-open selector advertises everything.
    prompt: Option<String>,
}

impl TurnSelectionView {
    /// The selection context over this view.
    ///
    /// Same shape either selector trait receives: the turn, the run's
    /// opening prompt, and the conversation the request carries.
    fn context(&self) -> crate::tool::SelectionContext<'_> {
        crate::tool::SelectionContext {
            turn: self.turn,
            latest_user_message: self.prompt.as_deref(),
            conversation: &self.conversation,
        }
    }
}

/// Fold runs of adjacent text-only user messages into one message.
///
/// Salvage commits a failed run's prompt ahead of the next run's input,
/// and memory transients prepend a user-role message ahead of the
/// prompt, so the outbound request can otherwise carry consecutive
/// user turns. Providers differ in whether they accept that shape —
/// OpenAI allows it, Anthropic merges it server-side, and Gemini
/// documents multiturn requests as alternating roles — so the engine
/// coalesces the run itself: any stretch of adjacent
/// [`Role::User`](crate::message::Role::User) messages whose parts are
/// all non-empty [`Text`](MessagePart::Text) becomes a single user
/// message with one text part, the texts joined with `\n` in order.
///
/// A boundary next to anything else — a tool result, an image, an
/// empty part list — never merges. Tool-result messages ride
/// [`Role::User`](crate::message::Role::User) and their pairing with
/// the assistant's tool calls is load-bearing, so the all-text guard
/// is what keeps coalescing from corrupting a tool round-trip. The
/// fold is a request-build view only: machine state, committed
/// history, and serialized runs are untouched.
fn coalesce_adjacent_user_text(messages: Vec<Message>) -> Vec<Message> {
    let mut coalesced: Vec<Message> = Vec::with_capacity(messages.len());
    for message in messages {
        let merges_with_previous = matches!(coalesced.last(), Some(previous) if is_pure_user_text(previous))
            && is_pure_user_text(&message);
        if merges_with_previous {
            if let Some(previous) = coalesced.last_mut() {
                let mut texts = user_texts(previous);
                texts.extend(user_texts(&message));
                previous.parts = vec![MessagePart::Text {
                    text: texts.join("\n"),
                }];
            }
        } else {
            coalesced.push(message);
        }
    }
    coalesced
}

/// Resolve when `timeout` has elapsed — or never, when `timeout` is the
/// sentinel for "no deadline".
///
/// One spelling of the turn-timeout idiom for every race that observes
/// it, so a request and the metadata lookup before it read the same
/// clock the same way.
async fn elapse_after(timeout: std::time::Duration) {
    if timeout == std::time::Duration::MAX {
        std::future::pending::<()>().await;
    } else {
        tokio::time::sleep(timeout).await;
    }
}

/// The handler's next event, or `None` once the stream ends — unless
/// cancellation or `deadline` lands first.
///
/// Under a deadline the race is biased, cancellation ahead of the timer,
/// so a run cancelled as its budget runs out reports the cancellation
/// rather than a timeout it never had — the same precedence the
/// non-streaming race gives it. A `None` deadline leaves the handler's
/// own timing untouched: only a request whose metadata lookup drew on
/// the turn's budget gets an engine-side deadline, the handler's total
/// already covering the rest.
///
/// # Errors
///
/// [`LoopError::Cancelled`] when `cancel` fires under a deadline, or
/// when `pause` does — a pause cuts the stream the way a cancellation
/// does, without committing its partial deltas, and the caller tells the
/// two apart from the signals themselves; [`LoopError::Api`] naming the
/// turn timeout when `deadline` passes before the stream yields — the
/// request outlived its share.
#[cfg(feature = "streaming")]
pub(super) async fn next_before_deadline<S>(
    stream: &mut S,
    deadline: Option<tokio::time::Instant>,
    budget: RequestBudget,
    cancel: &crate::cancel::CancelSignal,
    pause: &crate::cancel::PauseSignal,
) -> Result<Option<Result<HandlerEvent, StreamHandlerError>>, LoopError>
where
    S: futures::Stream<Item = Result<HandlerEvent, StreamHandlerError>> + Unpin,
{
    let next = match deadline {
        None => tokio::select! {
            biased;
            () = pause.notified() => return Err(LoopError::Cancelled),
            next = stream.next() => next,
        },
        Some(deadline) => tokio::select! {
            biased;
            () = cancel.notified() => return Err(LoopError::Cancelled),
            () = pause.notified() => return Err(LoopError::Cancelled),
            () = tokio::time::sleep_until(deadline) => return Err(budget.expired()),
            next = stream.next() => next,
        },
    };
    Ok(next)
}

/// Record that the turn in flight was cut by a pause, not a failure.
///
/// A `Cancelled` error is the pause's cut when the run is not cancelled
/// and a pause is pending — the only way that error arises here without
/// a cancellation — and the drive loop parks the machine instead of
/// failing the run. Any other result, or a real cancellation, leaves the
/// flag alone. A free function over the loop's pieces so the streaming
/// reader, which holds other borrows of the loop, can call it.
fn note_pause_cut(
    paused_mid_turn: &std::sync::atomic::AtomicBool,
    is_cancelled: bool,
    pause: &crate::cancel::PauseSignal,
    error: Option<&LoopError>,
) {
    if matches!(error, Some(LoopError::Cancelled)) && !is_cancelled && pause.is_pause_requested() {
        paused_mid_turn.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The share of a turn's wall-clock budget left to the model request.
///
/// The turn timeout funds one request, and the metadata lookup that may
/// precede it (`refuse_unsupported_documents`) draws on the same sum from
/// the instant it began. [`after_lookup`](Self::after_lookup) anchors the
/// budget to that instant, so the request gets what remains of one
/// deadline — the lookup's time, the request's construction, and the
/// request itself all come out of it — rather than a fresh whole: on
/// either turn path, lookup plus request cannot run past one turn
/// timeout.
#[derive(Clone, Copy, Debug)]
pub(super) struct RequestBudget {
    /// The turn's whole budget, which a timeout reports by name.
    ///
    /// The turn timeout as configured, whatever the lookup took; the
    /// message a request that outlives its share carries names this
    /// figure, so a host reads one number for the turn either way.
    budget: std::time::Duration,

    /// When the metadata lookup ahead of the request began.
    ///
    /// The anchor of the whole turn: everything after it is charged
    /// against `budget`. `None` when no lookup ran — the request carried
    /// no document — so the request keeps the whole budget and the
    /// handler's own deadline.
    lookup_started: Option<tokio::time::Instant>,
}

impl RequestBudget {
    /// The request's share of a turn's `budget` once a lookup that began
    /// at `lookup_started` is over — `None` when no lookup ran.
    ///
    /// The one constructor: the anchor is the instant the lookup began,
    /// not the instant it ended, so the time spent building the request
    /// afterwards is charged too.
    pub(super) fn after_lookup(
        lookup_started: Option<tokio::time::Instant>,
        budget: std::time::Duration,
    ) -> Self {
        Self {
            budget,
            lookup_started,
        }
    }

    /// Whether the budget is the never-firing sentinel.
    ///
    /// The passthrough handler's budget is this sentinel: nothing is
    /// timed, lookup included, and no deadline is ever derived from it.
    fn is_untimed(self) -> bool {
        self.budget == std::time::Duration::MAX
    }

    /// What has been charged so far.
    ///
    /// Everything since the lookup began, read from the clock each time;
    /// nothing when no lookup ran.
    fn spent(self) -> std::time::Duration {
        self.lookup_started
            .map_or(std::time::Duration::ZERO, |started| started.elapsed())
    }

    /// What the request itself may still spend.
    ///
    /// The budget less everything since the lookup began, saturating at
    /// zero; the whole sentinel when the turn is untimed, since there is
    /// nothing to divide.
    pub(super) fn remaining(self) -> std::time::Duration {
        if self.is_untimed() {
            self.budget
        } else {
            self.budget.saturating_sub(self.spent())
        }
    }

    /// Whether the budget is already spent before the request can start.
    ///
    /// `true` only for a timed turn that ran a lookup and has nothing
    /// left: the lookup used the whole budget, or the request's
    /// construction finished after the deadline. The request is then
    /// never started — it could only fail.
    pub(super) fn exhausted(self) -> bool {
        self.lookup_started.is_some() && !self.is_untimed() && self.remaining().is_zero()
    }

    /// The failure of an exhausted turn: the cancellation when the run
    /// was cancelled as its budget ran out, the timeout otherwise.
    ///
    /// The exhaustion guards run before any cancellation-first race, so
    /// they read the signal themselves — a turn cancelled in the window
    /// between the lookup and the request reports the cancellation and
    /// takes the booking bypass, exactly as a cancelled request would,
    /// while an exhausted turn nobody cancelled keeps the timeout.
    pub(super) fn expired_unless_cancelled(
        self,
        cancel: &crate::cancel::CancelSignal,
    ) -> LoopError {
        if cancel.is_cancelled() {
            LoopError::Cancelled
        } else {
            self.expired()
        }
    }

    /// The instant the request must finish by, or `None` when no
    /// engine-side deadline applies: a request that ran no lookup keeps
    /// the handler's own, and an untimed turn has none to charge.
    ///
    /// The lookup's start plus the whole budget — never a fresh interval
    /// from now — so a request built slowly starts with less, not anew.
    /// Only the streaming path reads it — the non-streaming path races
    /// [`remaining`](Self::remaining) directly — so it exists under the
    /// `streaming` feature alone.
    #[cfg(feature = "streaming")]
    pub(super) fn deadline(self) -> Option<tokio::time::Instant> {
        if self.is_untimed() {
            return None;
        }
        self.lookup_started?.checked_add(self.budget)
    }

    /// The failure of a request that outlived its share.
    ///
    /// The same `Api` error and the same wording a request that outlived
    /// an unshared budget gets, so a host cannot tell the two apart from
    /// the message — by design, since the turn cost the same either way.
    fn expired(self) -> LoopError {
        LoopError::Api(format!("request timed out after {:?}", self.budget))
    }
}

/// Whether a message carries a [`Document`](MessagePart::Document) part.
///
/// Read over the transients, the committed history, and the pending
/// messages alike, since a host may place a document in any of the
/// three: the consolidated attachment ride lands among the transients,
/// and a steering push lands in the pending set.
fn carries_document(message: &Message) -> bool {
    message
        .parts
        .iter()
        .any(|part| matches!(part, MessagePart::Document { .. }))
}

/// Check whether a message is a user message of nothing but text.
///
/// The coalescing guard behind
/// [`coalesce_adjacent_user_text`]: `true` only for a
/// [`Role::User`](crate::message::Role::User) message with a
/// non-empty part list whose every part is
/// [`Text`](MessagePart::Text). An empty part list never coalesces —
/// a degenerate message must not weld itself onto a neighbor.
fn is_pure_user_text(message: &Message) -> bool {
    message.role == Role::User
        && !message.parts.is_empty()
        && message
            .parts
            .iter()
            .all(|part| matches!(part, MessagePart::Text { .. }))
}

/// Collect the text parts of a message in order.
///
/// Companion to [`is_pure_user_text`]: on a message that passed the
/// guard this yields every text payload for concatenation. Non-text
/// parts, if any ever reach it, are skipped rather than stringified.
fn user_texts(message: &Message) -> Vec<String> {
    message
        .parts
        .iter()
        .filter_map(|part| match part {
            MessagePart::Text { text } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[cfg(all(test, feature = "streaming"))]
mod tests {
    use super::*;
    use crate::api::error::ApiError;

    // Minimal ApiClient so the `BareLoop<C>` associated fn is callable.
    struct StubClient;
    impl ApiClient for StubClient {
        fn model(&self) -> String {
            "stub".to_string()
        }
        fn stream_messages(
            &self,
            _request: &crate::api::StreamRequest,
        ) -> std::pin::Pin<
            Box<dyn futures::Stream<Item = Result<StreamEvent, ApiError>> + Send + 'static>,
        > {
            Box::pin(futures::stream::empty())
        }
        fn create_message(
            &self,
            _request: &crate::api::StreamRequest,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<Output = Result<crate::api::NonStreamingResponse, ApiError>>
                    + Send
                    + '_,
            >,
        > {
            Box::pin(async {
                Ok(crate::api::NonStreamingResponse {
                    message: crate::message::Message::assistant(""),
                    stop_reason: crate::stream::StreamStopReason::EndTurn,
                    usage: Some(crate::stream::Usage::default()),
                })
            })
        }
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn repetition_event_partial_bytes_follows_the_verdict_s_partial_flag() {
        // The verdict's own flag gates the tally: a live abort with
        // dispatched bytes reports them, and a verdict without partial
        // data — the completed-fallback rejection, whatever its usage
        // report — reports zero, never the dead attempt's tally.
        assert_eq!(
            BareLoop::<StubClient>::repetition_event_partial_bytes(false, 3_136),
            0,
            "a verdict without partial data speaks for the refused completion, \
             not the dead streaming attempt"
        );
        assert_eq!(
            BareLoop::<StubClient>::repetition_event_partial_bytes(true, 3_136),
            3_136,
            "a live-abort verdict reports the stream's dispatched bytes"
        );
    }

    #[test]
    fn map_handler_error_escalation() {
        let mapped =
            BareLoop::<StubClient>::map_handler_error(StreamHandlerError::RateLimitEscalation {
                attempts: 3,
                retry_after: Some(std::time::Duration::from_secs(12)),
            });
        match mapped {
            LoopError::RateLimitEscalation {
                attempts,
                retry_after,
            } => {
                assert_eq!(attempts, 3);
                assert_eq!(retry_after, Some(std::time::Duration::from_secs(12)));
            }
            other => panic!("expected RateLimitEscalation, got {other:?}"),
        }
    }

    #[test]
    fn adjacent_text_only_users_coalesce_newline_joined() {
        let coalesced =
            coalesce_adjacent_user_text(vec![Message::user("first"), Message::user("second")]);
        assert_eq!(
            coalesced.len(),
            1,
            "two adjacent text-only user messages must leave as one message"
        );
        assert_eq!(
            coalesced[0].parts.len(),
            1,
            "the coalesced message carries a single text part"
        );
        assert_eq!(
            coalesced[0].text_content(),
            "first\nsecond",
            "the coalesced message joins the texts with a newline in order"
        );
    }

    #[test]
    fn a_run_of_three_users_coalesces_in_order() {
        let coalesced = coalesce_adjacent_user_text(vec![
            Message::user("first"),
            Message::user("second"),
            Message::user("third"),
        ]);
        assert_eq!(
            coalesced[0].text_content(),
            "first\nsecond\nthird",
            "a longer run folds progressively, preserving order"
        );
    }

    #[test]
    fn a_tool_result_bearing_user_blocks_coalescing() {
        let coalesced = coalesce_adjacent_user_text(vec![
            Message::user("prompt"),
            Message {
                role: Role::User,
                parts: vec![MessagePart::ToolResult {
                    call_id: "call-1".to_string(),
                    name: "echo".to_string(),
                    output: crate::message::ToolContent::from("ok"),
                    is_error: None,
                    retention: None,
                }],
            },
        ]);
        assert_eq!(
            coalesced.len(),
            2,
            "a tool-result boundary must never merge — the call/result pairing is load-bearing"
        );
        assert_eq!(
            coalesced[0].text_content(),
            "prompt",
            "the text message before the boundary is unchanged"
        );
        assert!(
            matches!(
                coalesced[1].parts.first(),
                Some(MessagePart::ToolResult { call_id, .. }) if call_id == "call-1"
            ),
            "the tool-result message survives intact"
        );
    }

    #[test]
    fn an_image_bearing_user_blocks_coalescing() {
        let coalesced = coalesce_adjacent_user_text(vec![
            Message::user("look at this"),
            Message {
                role: Role::User,
                parts: vec![MessagePart::Image {
                    source: crate::message::ImageSource::new_base64("image/png", "aGk="),
                }],
            },
        ]);
        assert_eq!(
            coalesced.len(),
            2,
            "an image-bearing user message must keep its boundary"
        );
    }

    #[test]
    fn non_user_roles_never_coalesce() {
        let coalesced = coalesce_adjacent_user_text(vec![
            Message::assistant("reply"),
            Message::assistant("follow-up"),
        ]);
        assert_eq!(
            coalesced.len(),
            2,
            "assistant messages must pass through unchanged"
        );
    }

    #[test]
    fn empty_parts_messages_never_coalesce() {
        let coalesced = coalesce_adjacent_user_text(vec![
            Message {
                role: Role::User,
                parts: Vec::new(),
            },
            Message::user("prompt"),
        ]);
        assert_eq!(
            coalesced.len(),
            2,
            "a degenerate empty-parts message must not weld itself onto a neighbor"
        );
    }
}
