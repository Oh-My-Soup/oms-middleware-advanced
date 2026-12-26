//! Mesh-compatible worker orchestration traits, typed worker/assignment IDs, lifecycle events,
//! and an in-memory reference mesh runtime ([`InMemoryWorkerMesh`]).
//!
//! Trait shapes align 1:1 with `oms-mesh::channels::{WorkerHost, MemberHandle, MemberEvent,
//! TurnOutcome}` so an `oms-mesh` node adapter can implement [`VibeWorkerMesh`] directly without
//! coupling `oms-middleware-advanced` to transport or SQLite dependencies.

use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    str::FromStr,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::ContentDigest;
use serde::{Deserialize, Deserializer, Serialize, de};

use crate::{
    error::AdvancedMiddlewareError, redaction::redact_sensitive_text, vibe::mode::VibeCliFlavor,
};

/// Maximum length of a validated [`WorkerSessionId`].
pub const MAX_WORKER_SESSION_ID_LEN: usize = 48;

/// Validated typed identifier for a persistent Vibe worker session (`CS-27`, `CS-82`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct WorkerSessionId(String);

impl WorkerSessionId {
    /// Validate and construct a bounded [`WorkerSessionId`] (`^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$`).
    pub fn new(raw: impl Into<String>) -> Result<Self, AdvancedMiddlewareError> {
        let id = raw.into();
        if id.is_empty() {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "worker_session_id",
                reason: "worker session id must not be empty".to_owned(),
            });
        }
        if id.len() > MAX_WORKER_SESSION_ID_LEN {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "worker_session_id",
                reason: format!(
                    "length {} exceeds max {MAX_WORKER_SESSION_ID_LEN}",
                    id.len()
                ),
            });
        }
        let Some(first) = id.bytes().next() else {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "worker_session_id",
                reason: "worker session id must not be empty".to_owned(),
            });
        };
        if !first.is_ascii_alphanumeric() {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "worker_session_id",
                reason: "must start with an ASCII letter or digit".to_owned(),
            });
        }
        if !id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "worker_session_id",
                reason: "must contain only ASCII letters, digits, `-`, or `_`".to_owned(),
            });
        }
        Ok(Self(id))
    }

    /// Borrow the underlying worker session identifier string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for WorkerSessionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl FromStr for WorkerSessionId {
    type Err = AdvancedMiddlewareError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::new(raw)
    }
}

impl<'de> Deserialize<'de> for WorkerSessionId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(de::Error::custom)
    }
}

/// Checked monotonic assignment identifier issued by [`crate::vibe::VibeDirector`] (`CS-27`,
/// `CS-36`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AssignmentId(u64);

impl AssignmentId {
    /// Construct an [`AssignmentId`] from a non-zero `u64`.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// First assignment ID (`1`).
    pub const fn initial() -> Self {
        Self(1)
    }

    /// Raw numeric identifier.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Advance to the next non-wrapping assignment identifier.
    pub fn checked_next(self) -> Result<Self, AdvancedMiddlewareError> {
        self.0.checked_add(1).map(Self).ok_or_else(|| {
            AdvancedMiddlewareError::InvalidConstraint("assignment id overflow".to_owned())
        })
    }
}

impl fmt::Display for AssignmentId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "assignment:{}", self.0)
    }
}

/// Lifecycle state of a persistent Vibe worker session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerState {
    Starting,
    Running,
    Idle,
    AwaitingReview,
    Dead,
}

impl WorkerState {
    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Running => "running",
            Self::Idle => "idle",
            Self::AwaitingReview => "awaiting_review",
            Self::Dead => "dead",
        }
    }
}

/// Terminal status of one worker turn execution (mirrors `oms-mesh::channels::TurnOutcome`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VibeTurnStatus {
    Completed,
    Failed,
    Cancelled,
}

/// Director review verdict recorded via `vibe_review` or `/vibe review`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerReviewVerdict {
    Approved,
    ChangesRequested,
    Rejected,
}

impl WorkerReviewVerdict {
    /// Canonical label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Approved => "approved",
            Self::ChangesRequested => "changes_requested",
            Self::Rejected => "rejected",
        }
    }
}

impl FromStr for WorkerReviewVerdict {
    type Err = AdvancedMiddlewareError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "approve" | "approved" => Ok(Self::Approved),
            "changes" | "request-changes" | "changes_requested" => Ok(Self::ChangesRequested),
            "reject" | "rejected" => Ok(Self::Rejected),
            other => Err(AdvancedMiddlewareError::InvalidCommand(format!(
                "unknown review verdict `{}` (expected `approve`, `changes`, or `reject`)",
                redact_sensitive_text(other)
            ))),
        }
    }
}

/// Reason a persistent worker session was tombstoned (`vibe/lifecycle.ts` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VibeTombstoneReason {
    ExplicitKill,
    ModeExit,
    SpawnFailed,
    Unrecoverable,
}

/// Durable Vibe lifecycle event emitted by [`crate::vibe::VibeDirector`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "kebab-case")]
pub enum VibeLifecycleEvent {
    Spawn {
        worker_id: WorkerSessionId,
        flavor: VibeCliFlavor,
        role: String,
    },
    TurnStarted {
        worker_id: WorkerSessionId,
        assignment_id: AssignmentId,
        turn: u32,
    },
    TurnSettled {
        worker_id: WorkerSessionId,
        assignment_id: AssignmentId,
        status: VibeTurnStatus,
    },
    ReviewRecorded {
        worker_id: WorkerSessionId,
        verdict: WorkerReviewVerdict,
    },
    Tombstone {
        worker_id: WorkerSessionId,
        reason: VibeTombstoneReason,
    },
}

/// Specification passed to [`VibeWorkerMesh::spawn_worker`] (aligns with
/// `oms-mesh::channels::SpawnRequest`).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeWorkerSpawnSpec {
    pub worker_id: WorkerSessionId,
    pub flavor: VibeCliFlavor,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_hint: Option<String>,
    pub initial_task: String,
    /// Workers receive delegated mutation authority under host policy; the director never holds it.
    pub allow_mutations: bool,
    #[serde(default)]
    pub allowed_paths: Vec<String>,
}

impl fmt::Debug for VibeWorkerSpawnSpec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VibeWorkerSpawnSpec")
            .field("worker_id", &self.worker_id)
            .field("flavor", &self.flavor)
            .field("role", &self.role)
            .field(
                "model_hint",
                &self.model_hint.as_deref().map(redact_sensitive_text),
            )
            .field("initial_task_bytes", &self.initial_task.len())
            .field("allow_mutations", &self.allow_mutations)
            .field("allowed_paths", &self.allowed_paths)
            .finish()
    }
}

/// Runtime metadata returned when a worker session spawns on the mesh.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerRuntimeInfo {
    pub worker_id: WorkerSessionId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_resolved: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persistent_session_ref: Option<String>,
}

/// Dispatch payload sent to an existing persistent worker session (aligns with
/// `oms-mesh::channels::MemberEvent::{Wake, Steer}`).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VibeWorkerDispatch {
    /// Start a new turn on an idle persistent worker (`MemberEvent::Wake`).
    StartTurn {
        assignment_id: AssignmentId,
        instruction: String,
    },
    /// Steer an active in-flight worker turn (`MemberEvent::Steer`).
    SteerTurn {
        assignment_id: AssignmentId,
        note: String,
    },
}

impl fmt::Debug for VibeWorkerDispatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StartTurn {
                assignment_id,
                instruction,
            } => formatter
                .debug_struct("StartTurn")
                .field("assignment_id", assignment_id)
                .field("instruction_bytes", &instruction.len())
                .finish(),
            Self::SteerTurn {
                assignment_id,
                note,
            } => formatter
                .debug_struct("SteerTurn")
                .field("assignment_id", assignment_id)
                .field("note_bytes", &note.len())
                .finish(),
        }
    }
}

/// How the worker mesh accepted a dispatch request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VibeDispatchMode {
    StartedTurn,
    SteeredRunningTurn,
    QueuedForNextTurn,
}

/// Acknowledgment returned by [`VibeWorkerMesh::dispatch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeDispatchAck {
    pub worker_id: WorkerSessionId,
    pub assignment_id: AssignmentId,
    pub mode: VibeDispatchMode,
}

/// Result produced by a worker turn upon settling (aligns with `oms-mesh::channels::TurnOutcome`).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeWorkerTurnResult {
    pub assignment_id: AssignmentId,
    pub status: VibeTurnStatus,
    pub summary: String,
    #[serde(default)]
    pub modified_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff_digest: Option<ContentDigest>,
    #[serde(default)]
    pub tool_calls_executed: u32,
}

impl fmt::Debug for VibeWorkerTurnResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VibeWorkerTurnResult")
            .field("assignment_id", &self.assignment_id)
            .field("status", &self.status)
            .field("summary", &redact_sensitive_text(&self.summary))
            .field("modified_files", &self.modified_files)
            .field("diff_digest", &self.diff_digest)
            .field("tool_calls_executed", &self.tool_calls_executed)
            .finish()
    }
}

/// Mesh-compatible persistent worker orchestration trait consumed by [`crate::vibe::VibeDirector`].
///
/// Mirrors `oms-mesh::channels::{ChannelBus, WorkerHost, MemberHandle}` semantics so an
/// `oms-mesh` node can back `VibeDirector` with a thin adapter while keeping zero heavy
/// dependencies in this crate.
#[async_trait]
pub trait VibeWorkerMesh: Send + Sync {
    /// Spawn a new persistent worker session on the mesh.
    async fn spawn_worker(
        &self,
        spec: VibeWorkerSpawnSpec,
    ) -> Result<WorkerRuntimeInfo, AdvancedMiddlewareError>;

    /// Send a follow-up turn or steering note to an existing persistent worker session.
    async fn dispatch(
        &self,
        worker_id: &WorkerSessionId,
        dispatch: VibeWorkerDispatch,
    ) -> Result<VibeDispatchAck, AdvancedMiddlewareError>;

    /// Poll for the next settled turn result from `worker_id`, if any.
    async fn poll_result(
        &self,
        worker_id: &WorkerSessionId,
    ) -> Result<Option<VibeWorkerTurnResult>, AdvancedMiddlewareError>;

    /// Terminate a worker session; returns `true` if an in-flight turn was cancelled.
    async fn terminate_worker(
        &self,
        worker_id: &WorkerSessionId,
        reason: &str,
    ) -> Result<bool, AdvancedMiddlewareError>;
}

/// Synchronous/async turn executor pluggable into [`InMemoryWorkerMesh`].
#[async_trait]
pub trait VibeWorkerExecutor: Send + Sync {
    /// Execute one delegated worker turn and return its structured result.
    async fn run_turn(
        &self,
        worker_id: &WorkerSessionId,
        flavor: VibeCliFlavor,
        turn_index: u32,
        assignment_id: AssignmentId,
        instruction: &str,
        allowed_paths: &[String],
    ) -> Result<VibeWorkerTurnResult, AdvancedMiddlewareError>;
}

#[derive(Debug)]
struct InMemoryWorkerEntry {
    flavor: VibeCliFlavor,
    allowed_paths: Vec<String>,
    turns_run: u32,
    terminated: bool,
    settled_results: VecDeque<VibeWorkerTurnResult>,
}

/// Reference in-memory [`VibeWorkerMesh`] implementation for local orchestration and testing.
///
/// Its [`VibeWorkerExecutor`] does the work. The default mesh has none, so it refuses every turn.
pub struct InMemoryWorkerMesh {
    executor: Option<Arc<dyn VibeWorkerExecutor>>,
    workers: Mutex<BTreeMap<WorkerSessionId, InMemoryWorkerEntry>>,
}

impl Default for InMemoryWorkerMesh {
    fn default() -> Self {
        Self {
            executor: None,
            workers: Mutex::new(BTreeMap::new()),
        }
    }
}

impl fmt::Debug for InMemoryWorkerMesh {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("InMemoryWorkerMesh")
            .field("has_executor", &self.executor.is_some())
            .finish_non_exhaustive()
    }
}

impl InMemoryWorkerMesh {
    /// Construct an [`InMemoryWorkerMesh`] driven by a custom [`VibeWorkerExecutor`].
    pub fn with_executor(executor: Arc<dyn VibeWorkerExecutor>) -> Self {
        Self {
            executor: Some(executor),
            workers: Mutex::new(BTreeMap::new()),
        }
    }

    /// Manually enqueue a settled turn result for a worker (useful for testing asynchronous
    /// settlement flows).
    pub fn push_settled_result(
        &self,
        worker_id: &WorkerSessionId,
        result: VibeWorkerTurnResult,
    ) -> Result<(), AdvancedMiddlewareError> {
        let mut guard = self
            .workers
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("in_memory_worker_mesh"))?;
        let Some(entry) = guard.get_mut(worker_id) else {
            return Err(AdvancedMiddlewareError::WorkerNotFound {
                worker_id: worker_id.as_str().to_owned(),
            });
        };
        entry.settled_results.push_back(result);
        Ok(())
    }
}

#[async_trait]
impl VibeWorkerMesh for InMemoryWorkerMesh {
    async fn spawn_worker(
        &self,
        spec: VibeWorkerSpawnSpec,
    ) -> Result<WorkerRuntimeInfo, AdvancedMiddlewareError> {
        let mut guard = self
            .workers
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("in_memory_worker_mesh"))?;
        let model_resolved = spec
            .model_hint
            .clone()
            .or_else(|| Some(format!("vibe-{}", spec.flavor.as_str())));
        let persistent_session_ref = Some(format!("agent://local/{}", spec.worker_id));
        guard.insert(
            spec.worker_id.clone(),
            InMemoryWorkerEntry {
                flavor: spec.flavor,
                allowed_paths: spec.allowed_paths,
                turns_run: 0,
                terminated: false,
                settled_results: VecDeque::new(),
            },
        );
        Ok(WorkerRuntimeInfo {
            worker_id: spec.worker_id,
            model_resolved,
            persistent_session_ref,
        })
    }

    async fn dispatch(
        &self,
        worker_id: &WorkerSessionId,
        dispatch: VibeWorkerDispatch,
    ) -> Result<VibeDispatchAck, AdvancedMiddlewareError> {
        let Some(executor) = &self.executor else {
            return Err(AdvancedMiddlewareError::backend_failed(
                "vibe_worker_mesh",
                "no executor is attached, so nobody would do the work",
            ));
        };

        let (assignment_id, instruction, flavor, next_turn, allowed_paths, mode) = {
            let mut guard = self
                .workers
                .lock()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("in_memory_worker_mesh"))?;
            let Some(entry) = guard.get_mut(worker_id) else {
                return Err(AdvancedMiddlewareError::WorkerNotFound {
                    worker_id: worker_id.as_str().to_owned(),
                });
            };
            if entry.terminated {
                return Err(AdvancedMiddlewareError::InvalidWorkerState {
                    worker_id: worker_id.as_str().to_owned(),
                    state: "dead".to_owned(),
                    action: "dispatch".to_owned(),
                });
            }
            entry.turns_run = entry.turns_run.saturating_add(1);
            let (assignment_id, instruction, mode) = match dispatch {
                VibeWorkerDispatch::StartTurn {
                    assignment_id,
                    instruction,
                } => (assignment_id, instruction, VibeDispatchMode::StartedTurn),
                VibeWorkerDispatch::SteerTurn {
                    assignment_id,
                    note,
                } => (assignment_id, note, VibeDispatchMode::SteeredRunningTurn),
            };
            (
                assignment_id,
                instruction,
                entry.flavor,
                entry.turns_run,
                entry.allowed_paths.clone(),
                mode,
            )
        };

        let result = executor
            .run_turn(
                worker_id,
                flavor,
                next_turn,
                assignment_id,
                &instruction,
                &allowed_paths,
            )
            .await?;
        let mut guard = self
            .workers
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("in_memory_worker_mesh"))?;
        if let Some(entry) = guard.get_mut(worker_id) {
            entry.settled_results.push_back(result);
        }

        Ok(VibeDispatchAck {
            worker_id: worker_id.clone(),
            assignment_id,
            mode,
        })
    }

    async fn poll_result(
        &self,
        worker_id: &WorkerSessionId,
    ) -> Result<Option<VibeWorkerTurnResult>, AdvancedMiddlewareError> {
        let mut guard = self
            .workers
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("in_memory_worker_mesh"))?;
        let Some(entry) = guard.get_mut(worker_id) else {
            return Err(AdvancedMiddlewareError::WorkerNotFound {
                worker_id: worker_id.as_str().to_owned(),
            });
        };
        Ok(entry.settled_results.pop_front())
    }

    async fn terminate_worker(
        &self,
        worker_id: &WorkerSessionId,
        _reason: &str,
    ) -> Result<bool, AdvancedMiddlewareError> {
        let mut guard = self
            .workers
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("in_memory_worker_mesh"))?;
        let Some(entry) = guard.get_mut(worker_id) else {
            return Err(AdvancedMiddlewareError::WorkerNotFound {
                worker_id: worker_id.as_str().to_owned(),
            });
        };
        let had_pending = !entry.settled_results.is_empty();
        entry.terminated = true;
        entry.settled_results.clear();
        Ok(had_pending)
    }
}
