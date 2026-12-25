//! Director orchestration Slot 3 tools ([`VibeAssignTool`], [`VibeStatusTool`],
//! [`VibeReviewTool`]) implementing [`oms_sdk::Tool`].

use std::{fmt, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ContentBlock, MountMode, SchedulingClass, SpeculationClass,
    ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::{Deserialize, Serialize};

use crate::{
    error::AdvancedMiddlewareError,
    redaction::redact_sensitive_text,
    vibe::{
        director::VibeDirector,
        director_types::{VibeAssignRequest, VibeReviewRequest},
        mode::VibeCliFlavor,
        worker::{WorkerReviewVerdict, WorkerSessionId},
    },
};

/// Canonical tool identifier for [`VibeAssignTool`].
pub const VIBE_ASSIGN_TOOL_ID: &str = "vibe_assign";

/// Canonical tool identifier for [`VibeStatusTool`].
pub const VIBE_STATUS_TOOL_ID: &str = "vibe_status";

/// Canonical tool identifier for [`VibeReviewTool`].
pub const VIBE_REVIEW_TOOL_ID: &str = "vibe_review";

/// All canonical Vibe director orchestration tool IDs permitted while [`crate::vibe::AgentMode::Vibe`] is active.
pub const VIBE_DIRECTOR_TOOL_IDS: &[&str] = &[
    VIBE_ASSIGN_TOOL_ID,
    VIBE_STATUS_TOOL_ID,
    VIBE_REVIEW_TOOL_ID,
];

/// Structured input arguments accepted by [`VibeAssignTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VibeAssignInput {
    pub worker_id: WorkerSessionId,
    pub task: String,
    #[serde(default)]
    pub flavor: VibeCliFlavor,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_hint: Option<String>,
    #[serde(default)]
    pub allowed_paths: Vec<String>,
}

/// Slot 3 [`oms_sdk::Tool`] delegating file mutations and execution tasks to persistent workers.
pub struct VibeAssignTool {
    director: Arc<VibeDirector>,
}

impl fmt::Debug for VibeAssignTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VibeAssignTool")
            .finish_non_exhaustive()
    }
}

impl VibeAssignTool {
    /// Construct a [`VibeAssignTool`] backed by `director`.
    pub const fn new(director: Arc<VibeDirector>) -> Self {
        Self { director }
    }
}

#[async_trait]
impl Tool for VibeAssignTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: VIBE_ASSIGN_TOOL_ID.to_owned(),
            description: "Spawn or assign a task to a persistent Vibe worker session (fast or good flavor) that executes file edits and commands on behalf of the read-only director.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "required": ["worker_id", "task"],
                "additionalProperties": false,
                "properties": {
                    "worker_id": { "type": "string", "description": "Persistent worker session identifier." },
                    "task": { "type": "string", "description": "Concrete task or follow-up instruction for the worker." },
                    "flavor": { "type": "string", "enum": ["fast", "good"], "description": "Worker capability tier (defaults to `fast`)." },
                    "model_hint": { "type": "string", "description": "Optional explicit model selector override." },
                    "allowed_paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional relative path hints scoping the worker's task."
                    }
                }
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Medium,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::SessionAppend {
                session_scope: None,
            }],
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        _ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let input: VibeAssignInput =
            serde_json::from_value(invocation.arguments_json).map_err(|err| {
                SdkError::InvalidArgument(format!(
                    "invalid vibe_assign arguments: {}",
                    redact_sensitive_text(&err.to_string())
                ))
            })?;

        let outcome = self
            .director
            .assign_task(VibeAssignRequest {
                worker_id: input.worker_id,
                flavor: input.flavor,
                task: input.task,
                model_hint: input.model_hint,
                allowed_paths: input.allowed_paths,
            })
            .await
            .map_err(map_vibe_error)?;

        let verb = if outcome.spawned_new_worker {
            "Spawned and assigned"
        } else {
            "Assigned follow-up turn to"
        };
        let text = format!(
            "{verb} worker `{}` (assignment `{}`, turn {}, mode `{:?}`).",
            outcome.worker_id, outcome.assignment_id, outcome.turn_number, outcome.dispatch_mode
        );
        let details_json = serde_json::to_value(outcome)
            .map_err(|err| SdkError::Internal(format!("serialize vibe_assign outcome: {err}")))?;
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

/// Structured input arguments accepted by [`VibeStatusTool`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VibeStatusInput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_id: Option<WorkerSessionId>,
}

/// Slot 3 [`oms_sdk::Tool`] inspecting persistent Vibe worker states and settled turn summaries.
pub struct VibeStatusTool {
    director: Arc<VibeDirector>,
}

impl fmt::Debug for VibeStatusTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VibeStatusTool")
            .finish_non_exhaustive()
    }
}

impl VibeStatusTool {
    /// Construct a [`VibeStatusTool`] backed by `director`.
    pub const fn new(director: Arc<VibeDirector>) -> Self {
        Self { director }
    }
}

#[async_trait]
impl Tool for VibeStatusTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: VIBE_STATUS_TOOL_ID.to_owned(),
            description:
                "Inspect live and settled Vibe worker sessions, modified files, and review states."
                    .to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "worker_id": { "type": "string", "description": "Optional specific worker session ID to inspect." }
                }
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::Pure,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::SessionRead {
                session_scope: None,
            }],
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        _ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let input: VibeStatusInput =
            serde_json::from_value(invocation.arguments_json).map_err(|err| {
                SdkError::InvalidArgument(format!(
                    "invalid vibe_status arguments: {}",
                    redact_sensitive_text(&err.to_string())
                ))
            })?;

        let report = self
            .director
            .status(input.worker_id.as_ref())
            .await
            .map_err(map_vibe_error)?;

        let text = if report.workers.is_empty() {
            "No Vibe worker sessions active.".to_owned()
        } else {
            report
                .workers
                .iter()
                .map(|worker| {
                    let files = worker
                        .last_result
                        .as_ref()
                        .map_or(0, |res| res.modified_files.len());
                    format!(
                        "- `{}` [{}] {} ({} turn(s), {} modified file(s))",
                        worker.worker_id,
                        worker.flavor.as_str(),
                        worker.state.as_str(),
                        worker.turns_dispatched,
                        files
                    )
                })
                .collect::<Vec<_>>()
                .join("\n")
        };

        let details_json = serde_json::to_value(report)
            .map_err(|err| SdkError::Internal(format!("serialize vibe_status report: {err}")))?;
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

/// Structured input arguments accepted by [`VibeReviewTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VibeReviewInput {
    pub worker_id: WorkerSessionId,
    pub verdict: WorkerReviewVerdict,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feedback: Option<String>,
    #[serde(default)]
    pub terminate_worker: bool,
}

/// Slot 3 [`oms_sdk::Tool`] recording a director review verdict and optionally dispatching
/// revision instructions back to the persistent worker session.
pub struct VibeReviewTool {
    director: Arc<VibeDirector>,
}

impl fmt::Debug for VibeReviewTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VibeReviewTool")
            .finish_non_exhaustive()
    }
}

impl VibeReviewTool {
    /// Construct a [`VibeReviewTool`] backed by `director`.
    pub const fn new(director: Arc<VibeDirector>) -> Self {
        Self { director }
    }
}

#[async_trait]
impl Tool for VibeReviewTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: VIBE_REVIEW_TOOL_ID.to_owned(),
            description: "Review a Vibe worker session's output (`approved`, `changes_requested`, or `rejected`), optionally dispatching revision instructions or terminating the worker.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "required": ["worker_id", "verdict"],
                "additionalProperties": false,
                "properties": {
                    "worker_id": { "type": "string", "description": "Worker session identifier to review." },
                    "verdict": { "type": "string", "enum": ["approved", "changes_requested", "rejected"] },
                    "feedback": { "type": "string", "description": "Required when verdict is `changes_requested`." },
                    "terminate_worker": { "type": "boolean", "description": "Terminate worker after recording `approved` or `rejected`." }
                }
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::SessionAppend {
                session_scope: None,
            }],
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        _ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let input: VibeReviewInput =
            serde_json::from_value(invocation.arguments_json).map_err(|err| {
                SdkError::InvalidArgument(format!(
                    "invalid vibe_review arguments: {}",
                    redact_sensitive_text(&err.to_string())
                ))
            })?;

        let outcome = self
            .director
            .review(VibeReviewRequest {
                worker_id: input.worker_id,
                verdict: input.verdict,
                feedback: input.feedback,
                terminate_worker: input.terminate_worker,
            })
            .await
            .map_err(map_vibe_error)?;

        let mut text = format!(
            "Reviewed worker `{}` as `{}` (state: `{}`).",
            outcome.worker_id,
            outcome.verdict.as_str(),
            outcome.resulting_state.as_str()
        );
        if let Some(follow_up) = outcome.follow_up_assignment {
            text.push_str(" Dispatched follow-up `");
            text.push_str(&follow_up.to_string());
            text.push_str("`.");
        }
        let details_json = serde_json::to_value(outcome)
            .map_err(|err| SdkError::Internal(format!("serialize vibe_review outcome: {err}")))?;
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

/// Convenience factory creating all three Vibe director tools (`vibe_assign`, `vibe_status`,
/// `vibe_review`) bound to a shared [`VibeDirector`].
pub fn create_vibe_tools(director: Arc<VibeDirector>) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(VibeAssignTool::new(Arc::clone(&director))),
        Arc::new(VibeStatusTool::new(Arc::clone(&director))),
        Arc::new(VibeReviewTool::new(director)),
    ]
}

fn map_vibe_error(err: AdvancedMiddlewareError) -> SdkError {
    match err {
        AdvancedMiddlewareError::DirectorReadOnlyViolation { .. } => {
            SdkError::CapabilityDenied(err.to_string())
        }
        AdvancedMiddlewareError::WorkerNotFound { .. } => SdkError::NotFound(err.to_string()),
        AdvancedMiddlewareError::InvalidIdentifier { .. }
        | AdvancedMiddlewareError::InvalidConstraint(_)
        | AdvancedMiddlewareError::InvalidWorkerState { .. }
        | AdvancedMiddlewareError::WorkerLimitExceeded { .. }
        | AdvancedMiddlewareError::LimitExceeded { .. } => {
            SdkError::InvalidArgument(err.to_string())
        }
        other => SdkError::Internal(other.to_string()),
    }
}
