//! Configuration, request, outcome, and status DTOs for [`crate::vibe::VibeDirector`].

use oms_sdk::is_bidi_control;
use serde::{Deserialize, Serialize};

use crate::{
    error::AdvancedMiddlewareError,
    vibe::{
        mode::{AgentMode, VibeCliFlavor},
        worker::{
            AssignmentId, VibeDispatchMode, VibeWorkerTurnResult, WorkerReviewVerdict,
            WorkerSessionId, WorkerState,
        },
    },
};

/// Default maximum concurrent live workers orchestrated by a single [`crate::vibe::VibeDirector`]
/// (`CS-37`).
pub const MAX_VIBE_WORKERS: usize = 16;

/// Default maximum assignments dispatched to a single worker session (`CS-37`).
pub const MAX_VIBE_ASSIGNMENTS_PER_WORKER: u32 = 256;

/// Maximum UTF-8 byte length of a delegated task instruction or review feedback (`CS-37`).
pub const MAX_VIBE_TASK_BYTES: usize = 32 * 1024;

/// Maximum number of `allowed_paths` entries accepted per Vibe worker assignment (`CS-37`).
pub const MAX_VIBE_ALLOWED_PATHS: usize = 64;

/// Maximum UTF-8 byte length of a single `allowed_paths` element (`CS-37`).
pub const MAX_VIBE_ALLOWED_PATH_BYTES: usize = 512;

/// Maximum UTF-8 byte length of an optional `model_hint` selector (`CS-37`).
pub const MAX_VIBE_MODEL_HINT_BYTES: usize = 256;

/// Maximum lifecycle events retained in memory per director (`CS-37`).
pub const MAX_VIBE_LIFECYCLE_EVENTS: usize = 2_048;

/// Bounded configuration for [`crate::vibe::VibeDirector`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeDirectorConfig {
    pub initial_mode: AgentMode,
    pub max_workers: usize,
    pub max_assignments_per_worker: u32,
    pub max_task_bytes: usize,
    pub max_lifecycle_events: usize,
}

impl Default for VibeDirectorConfig {
    fn default() -> Self {
        Self {
            initial_mode: AgentMode::Vibe,
            max_workers: MAX_VIBE_WORKERS,
            max_assignments_per_worker: MAX_VIBE_ASSIGNMENTS_PER_WORKER,
            max_task_bytes: MAX_VIBE_TASK_BYTES,
            max_lifecycle_events: MAX_VIBE_LIFECYCLE_EVENTS,
        }
    }
}

impl VibeDirectorConfig {
    /// Validate bounds fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), AdvancedMiddlewareError> {
        if self.max_workers == 0 || self.max_workers > 128 {
            return Err(AdvancedMiddlewareError::InvalidConstraint(
                "max_workers must be in 1..=128".to_owned(),
            ));
        }
        if self.max_assignments_per_worker == 0 {
            return Err(AdvancedMiddlewareError::InvalidConstraint(
                "max_assignments_per_worker must be >= 1".to_owned(),
            ));
        }
        if self.max_task_bytes == 0 || self.max_task_bytes > 256 * 1024 {
            return Err(AdvancedMiddlewareError::InvalidConstraint(
                "max_task_bytes must be in 1..=262144".to_owned(),
            ));
        }
        if self.max_lifecycle_events == 0 || self.max_lifecycle_events > 16_384 {
            return Err(AdvancedMiddlewareError::InvalidConstraint(
                "max_lifecycle_events must be in 1..=16384".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Request to assign or continue work on a persistent Vibe worker session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VibeAssignRequest {
    pub worker_id: WorkerSessionId,
    pub flavor: VibeCliFlavor,
    pub task: String,
    pub model_hint: Option<String>,
    pub allowed_paths: Vec<String>,
}

impl VibeAssignRequest {
    /// Validate and normalize `model_hint` against [`MAX_VIBE_MODEL_HINT_BYTES`] (`CS-37`).
    pub(crate) fn validated_model_hint(&self) -> Result<Option<String>, AdvancedMiddlewareError> {
        let Some(raw_hint) = self.model_hint.as_deref() else {
            return Ok(None);
        };
        if raw_hint.len() > MAX_VIBE_MODEL_HINT_BYTES {
            return Err(AdvancedMiddlewareError::LimitExceeded {
                resource: "vibe_model_hint_bytes",
                max: MAX_VIBE_MODEL_HINT_BYTES,
                actual: raw_hint.len(),
            });
        }
        if raw_hint
            .chars()
            .any(|ch| ch.is_control() || is_bidi_control(ch))
        {
            return Err(AdvancedMiddlewareError::InvalidConstraint(
                "vibe model_hint must not contain control or bidirectional override characters"
                    .to_owned(),
            ));
        }
        let trimmed = raw_hint.trim();
        Ok((!trimmed.is_empty()).then(|| trimmed.to_owned()))
    }

    /// Validate and normalize `allowed_paths` against [`MAX_VIBE_ALLOWED_PATHS`],
    /// [`MAX_VIBE_ALLOWED_PATH_BYTES`], and cross-platform relative-path confinement rules
    /// (`CS-37`, `CS-85`).
    pub(crate) fn validated_allowed_paths(&self) -> Result<Vec<String>, AdvancedMiddlewareError> {
        if self.allowed_paths.len() > MAX_VIBE_ALLOWED_PATHS {
            return Err(AdvancedMiddlewareError::LimitExceeded {
                resource: "vibe_allowed_paths",
                max: MAX_VIBE_ALLOWED_PATHS,
                actual: self.allowed_paths.len(),
            });
        }
        let mut validated = Vec::with_capacity(self.allowed_paths.len());
        for raw_path in &self.allowed_paths {
            if raw_path.len() > MAX_VIBE_ALLOWED_PATH_BYTES {
                return Err(AdvancedMiddlewareError::LimitExceeded {
                    resource: "vibe_allowed_path_bytes",
                    max: MAX_VIBE_ALLOWED_PATH_BYTES,
                    actual: raw_path.len(),
                });
            }
            if raw_path
                .chars()
                .any(|ch| ch.is_control() || is_bidi_control(ch))
            {
                return Err(AdvancedMiddlewareError::InvalidConstraint(
                    "vibe allowed_paths entries must not contain control or bidirectional override characters"
                        .to_owned(),
                ));
            }
            let trimmed = raw_path.trim();
            if trimmed.is_empty() {
                return Err(AdvancedMiddlewareError::InvalidConstraint(
                    "vibe allowed_paths entries must not be empty".to_owned(),
                ));
            }
            if matches!(
                trimmed.as_bytes(),
                [drive, b':', ..] if drive.is_ascii_alphabetic()
            ) {
                return Err(AdvancedMiddlewareError::InvalidConstraint(
                    "vibe allowed_paths entries must not use Windows drive prefixes".to_owned(),
                ));
            }
            if trimmed.contains(':') {
                return Err(AdvancedMiddlewareError::InvalidConstraint(
                    "vibe allowed_paths entries must not contain `:`".to_owned(),
                ));
            }
            if trimmed.starts_with('/')
                || trimmed.starts_with('\\')
                || trimmed.split(['/', '\\']).any(|segment| segment == "..")
            {
                return Err(AdvancedMiddlewareError::InvalidConstraint(
                    "vibe allowed_paths entries must be relative paths without `..` traversal"
                        .to_owned(),
                ));
            }
            validated.push(trimmed.to_owned());
        }
        Ok(validated)
    }
}

/// Outcome returned by [`crate::vibe::VibeDirector::assign_task`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeAssignOutcome {
    pub worker_id: WorkerSessionId,
    pub assignment_id: AssignmentId,
    pub spawned_new_worker: bool,
    pub dispatch_mode: VibeDispatchMode,
    pub turn_number: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persistent_session_ref: Option<String>,
}

/// Request to review a worker session's completed work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VibeReviewRequest {
    pub worker_id: WorkerSessionId,
    pub verdict: WorkerReviewVerdict,
    pub feedback: Option<String>,
    pub terminate_worker: bool,
}

/// Outcome returned by [`crate::vibe::VibeDirector::review`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeReviewOutcome {
    pub worker_id: WorkerSessionId,
    pub verdict: WorkerReviewVerdict,
    pub resulting_state: WorkerState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_up_assignment: Option<AssignmentId>,
    pub terminated: bool,
}

/// Snapshot of a single persistent worker session managed by [`crate::vibe::VibeDirector`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeWorkerSnapshot {
    pub worker_id: WorkerSessionId,
    pub flavor: VibeCliFlavor,
    pub state: WorkerState,
    pub turns_dispatched: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_assignment: Option<AssignmentId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_resolved: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persistent_session_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_result: Option<VibeWorkerTurnResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_review: Option<WorkerReviewVerdict>,
}

/// Aggregated status report returned by [`crate::vibe::VibeDirector::status`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeStatusReport {
    pub mode: AgentMode,
    pub live_worker_count: usize,
    pub dead_worker_count: usize,
    pub workers: Vec<VibeWorkerSnapshot>,
}

/// Outcome returned by [`crate::vibe::VibeDirector::kill_worker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeKillOutcome {
    pub worker_id: WorkerSessionId,
    pub cancelled_in_flight: bool,
}

/// Result of executing a `/vibe` slash command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeCommandOutcome {
    pub mode: AgentMode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<VibeStatusReport>,
}
