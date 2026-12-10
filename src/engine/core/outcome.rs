//! Canonical translation of terminal [`MachineOutcome`] into [`LoopError`].
//!
//! The driver's `Done` arm and [`Loop::stop_reason`] both need to turn a
//! [`MachineOutcome`] into the [`LoopError`] propagated from `run()`. Before
//! this module existed, that translation was written in multiple places; this
//! is the single source of truth.
//!
//! The separate [`LoopError`] → hook-`RunEndReason` mapping lives with the
//! hooks feature in the driver's emission submodule.
//!
//! [`Loop::stop_reason`]: crate::engine::core::Loop::stop_reason

use crate::engine::core::MachineOutcome;
use crate::error::LoopError;

impl MachineOutcome {
    /// The canonical mapping from a terminal outcome to the [`LoopError`] the
    /// driver propagates from `run()`.
    ///
    /// Returns `None` for [`Completed`](MachineOutcome::Completed) — a clean
    /// completion is not an error — and for [`Paused`](MachineOutcome::Paused),
    /// a run that stopped cleanly to resume later. `max_turns` is the run's configured turn
    /// ceiling, needed to build [`LoopError::MaxTurnsExceeded`]; pass it from
    /// the [`RunConfig`](crate::engine::core::RunConfig) that started the run.
    ///
    /// Every site that translates an outcome into an error goes through here —
    /// the `Done` arm of `run()`, `stop_reason()`, and any future driver.
    #[must_use]
    pub fn to_loop_error(&self, max_turns: usize) -> Option<LoopError> {
        match self {
            MachineOutcome::Completed { .. } | MachineOutcome::Paused { .. } => None,
            MachineOutcome::MaxTurnsExceeded => {
                Some(LoopError::MaxTurnsExceeded { max: max_turns })
            }
            MachineOutcome::Cancelled => Some(LoopError::Cancelled),
            MachineOutcome::Failed { error } => Some(error.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pause_is_not_an_error() {
        assert_eq!(
            MachineOutcome::Paused { after_turn: 3 }.to_loop_error(10),
            None,
            "a paused run returns from the driver as Ok"
        );
        assert_eq!(
            MachineOutcome::Cancelled.to_loop_error(10),
            Some(LoopError::Cancelled),
            "while a cancellation still is one"
        );
    }
}
