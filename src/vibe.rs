//! Read-only director mode (`AgentMode::Vibe`) orchestrating persistent worker sessions (`vibe`).
//!
//! Enforces strict read-only tool gating on [`VibeDirector`] while delegating file mutations and
//! command execution to persistent worker sessions via mesh-compatible traits ([`VibeWorkerMesh`])
//! and dedicated director tools ([`VibeAssignTool`], [`VibeStatusTool`], [`VibeReviewTool`]) plus
//! `/vibe` slash commands.

#![cfg(feature = "vibe")]

mod director;
mod director_types;
mod middleware;
mod mode;
mod tools;
mod worker;

pub use self::{
    director::VibeDirector,
    director_types::{
        MAX_VIBE_ALLOWED_PATH_BYTES, MAX_VIBE_ALLOWED_PATHS, MAX_VIBE_ASSIGNMENTS_PER_WORKER,
        MAX_VIBE_LIFECYCLE_EVENTS, MAX_VIBE_MODEL_HINT_BYTES, MAX_VIBE_TASK_BYTES,
        MAX_VIBE_WORKERS, VibeAssignOutcome, VibeAssignRequest, VibeCommandOutcome,
        VibeDirectorConfig, VibeKillOutcome, VibeReviewOutcome, VibeReviewRequest,
        VibeStatusReport, VibeWorkerSnapshot,
    },
    mode::{AgentMode, VibeCliFlavor, VibeCommand, parse_vibe_command},
    tools::{
        VIBE_ASSIGN_TOOL_ID, VIBE_DIRECTOR_TOOL_IDS, VIBE_REVIEW_TOOL_ID, VIBE_STATUS_TOOL_ID,
        VibeAssignInput, VibeAssignTool, VibeReviewInput, VibeReviewTool, VibeStatusInput,
        VibeStatusTool, create_vibe_tools,
    },
    worker::{
        AssignmentId, InMemoryWorkerMesh, MAX_WORKER_SESSION_ID_LEN, VibeDispatchAck,
        VibeDispatchMode, VibeLifecycleEvent, VibeTombstoneReason, VibeTurnStatus,
        VibeWorkerDispatch, VibeWorkerExecutor, VibeWorkerMesh, VibeWorkerSpawnSpec,
        VibeWorkerTurnResult, WorkerReviewVerdict, WorkerRuntimeInfo, WorkerSessionId, WorkerState,
    },
};
