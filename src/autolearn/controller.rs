//! Session turn controller and Slot 5 [`oms_sdk::Middleware`] for `autolearn`
//! (`controller.ts` parity).

use std::{fmt, sync::RwLock};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, MiddlewareProposal, ModuleIdentity,
    PromptContribution, PromptRegion, SessionId, ToolInvocation, TrustClass,
};
use oms_sdk::{Middleware, SdkError};
use serde::{Deserialize, Serialize};

use crate::error::AdvancedMiddlewareError;

/// Default minimum tool calls in a completed turn before auto-capture triggers.
pub const DEFAULT_AUTOLEARN_MIN_TOOL_CALLS: u32 = 5;

/// Configuration for [`AutolearnController`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutolearnControllerConfig {
    pub enabled: bool,
    pub auto_continue: bool,
    pub min_tool_calls: u32,
}

impl Default for AutolearnControllerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            auto_continue: false,
            min_tool_calls: DEFAULT_AUTOLEARN_MIN_TOOL_CALLS,
        }
    }
}

/// Turn completion metadata evaluated by [`AutolearnController::on_turn_end`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AutolearnTurnSnapshot {
    pub aborted: bool,
    pub in_plan_mode: bool,
    pub in_goal_mode: bool,
}

/// Decision produced by [`AutolearnController::on_turn_end`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnCaptureDecision {
    Disabled,
    SkippedAborted,
    SkippedBelowToolThreshold,
    SkippedModeSuppressed,
    PassiveGuidanceOnly,
    TriggerCaptureTurn,
}

/// Build standing system-prompt instructions for auto-learning driven strictly by tool presence.
pub fn build_autolearn_instructions(
    manage_skill_present: bool,
    learn_present: bool,
) -> Option<String> {
    if !manage_skill_present {
        return None;
    }
    let mut text = "Auto-Learn: when you solve a recurring workflow or non-obvious failure mode, you may maintain an isolated Markdown skill inside `managed-skills/` using `manage_skill`. Never embed executable scripts or credentials.".to_owned();
    if learn_present {
        text.push_str(" Use `learn` to store concise reusable lessons to long-term memory alongside optional managed-skill updates.");
    }
    Some(text)
}

#[derive(Debug)]
struct ControllerState {
    config: AutolearnControllerConfig,
    tool_calls_this_turn: u32,
    turn_started_in_goal_mode: bool,
    manage_skill_present: bool,
    learn_present: bool,
}

/// Session turn controller and Slot 5 [`Middleware`] for `autolearn` (`controller.ts` parity).
pub struct AutolearnController {
    middleware_id: String,
    module_identity: ModuleIdentity,
    state: RwLock<ControllerState>,
}

impl fmt::Debug for AutolearnController {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AutolearnController")
            .field("middleware_id", &self.middleware_id)
            .finish_non_exhaustive()
    }
}

impl AutolearnController {
    /// Construct an [`AutolearnController`] advertising tool presence and live toggle settings.
    pub fn new(
        module_identity: ModuleIdentity,
        config: AutolearnControllerConfig,
        manage_skill_present: bool,
        learn_present: bool,
    ) -> Self {
        Self {
            middleware_id: "oms/middleware-advanced/autolearn".to_owned(),
            module_identity,
            state: RwLock::new(ControllerState {
                config,
                tool_calls_this_turn: 0,
                turn_started_in_goal_mode: false,
                manage_skill_present,
                learn_present,
            }),
        }
    }

    /// Update live controller settings mid-session.
    pub fn set_config(
        &self,
        config: AutolearnControllerConfig,
    ) -> Result<(), AdvancedMiddlewareError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_controller"))?;
        guard.config = config;
        Ok(())
    }

    /// Record the start of a primary turn (capturing whether goal mode was already active).
    pub fn on_turn_start(&self, in_goal_mode: bool) -> Result<(), AdvancedMiddlewareError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_controller"))?;
        guard.tool_calls_this_turn = 0;
        guard.turn_started_in_goal_mode = in_goal_mode;
        Ok(())
    }

    /// Record one completed tool call during the active turn.
    pub fn record_tool_call(&self) -> Result<u32, AdvancedMiddlewareError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_controller"))?;
        guard.tool_calls_this_turn = guard.tool_calls_this_turn.saturating_add(1);
        Ok(guard.tool_calls_this_turn)
    }

    /// Evaluate turn-end capture eligibility and reset per-turn counters atomically.
    pub fn on_turn_end(
        &self,
        snapshot: AutolearnTurnSnapshot,
    ) -> Result<TurnCaptureDecision, AdvancedMiddlewareError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_controller"))?;
        let tool_calls = guard.tool_calls_this_turn;
        let started_in_goal = guard.turn_started_in_goal_mode;
        guard.tool_calls_this_turn = 0;
        guard.turn_started_in_goal_mode = false;

        if snapshot.aborted {
            return Ok(TurnCaptureDecision::SkippedAborted);
        }
        if !guard.config.enabled {
            return Ok(TurnCaptureDecision::Disabled);
        }
        if tool_calls < guard.config.min_tool_calls {
            return Ok(TurnCaptureDecision::SkippedBelowToolThreshold);
        }
        if snapshot.in_plan_mode || snapshot.in_goal_mode || started_in_goal {
            return Ok(TurnCaptureDecision::SkippedModeSuppressed);
        }
        if guard.config.auto_continue {
            Ok(TurnCaptureDecision::TriggerCaptureTurn)
        } else {
            Ok(TurnCaptureDecision::PassiveGuidanceOnly)
        }
    }
}

#[async_trait]
impl Middleware for AutolearnController {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        _invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        Ok(MiddlewareProposal::AllowUnchanged)
    }

    async fn contribute_prompt(
        &self,
        _session_id: SessionId,
        _branch_id: BranchId,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let instructions = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("autolearn controller lock poisoned".to_owned()))?;
            if !guard.config.enabled {
                return Ok(Vec::new());
            }
            build_autolearn_instructions(guard.manage_skill_present, guard.learn_present)
        };
        let Some(text) = instructions else {
            return Ok(Vec::new());
        };

        let digest = ContentDigest::sha256_of(text.as_bytes());
        let short_hex = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
        let blob = BlobRef::new(format!("blob:autolearn:guidance:{short_hex}"))?;
        let cost = u64::try_from(text.len())
            .unwrap_or(u64::MAX)
            .div_ceil(4)
            .saturating_add(4);

        Ok(vec![PromptContribution {
            module_identity: self.module_identity.clone(),
            contribution_id: format!("autolearn-guidance-{short_hex}"),
            placement: PromptRegion::SystemInstructions,
            trust_class: TrustClass::TrustedStatic,
            priority: 60,
            scope: scope.clone(),
            content_ref: blob,
            estimated_cost: cost,
            provenance: "autolearn_controller:standing_guidance".to_owned(),
        }])
    }
}
