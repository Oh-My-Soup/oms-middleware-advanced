//! [`VibeDirector`] (`AgentMode::Vibe`) implementing [`oms_sdk::Middleware`]: enforces strict
//! read-only tool gating on the director while orchestrating persistent worker sessions across
//! `vibe_assign`, `vibe_status`, `vibe_review`, and `/vibe`.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, MiddlewareProposal, ModuleIdentity,
    PromptContribution, PromptRegion, SchedulingClass, SessionId, ToolDescriptor, ToolInvocation,
    TrustClass,
};
use oms_sdk::{Middleware, SdkError};

use crate::{
    error::AdvancedMiddlewareError,
    redaction::redact_sensitive_text,
    tool_class::{
        capability_grants_direct_mutation_or_exec, classify_tool_invocation, default_tool_classes,
        effective_descriptor_class,
    },
    vibe::{
        director_types::{
            VibeAssignOutcome, VibeAssignRequest, VibeCommandOutcome, VibeDirectorConfig,
            VibeKillOutcome, VibeReviewOutcome, VibeReviewRequest, VibeStatusReport,
            VibeWorkerSnapshot,
        },
        mode::{AgentMode, VibeCliFlavor, VibeCommand},
        tools::VIBE_DIRECTOR_TOOL_IDS,
        worker::{
            AssignmentId, VibeLifecycleEvent, VibeTombstoneReason, VibeTurnStatus,
            VibeWorkerDispatch, VibeWorkerMesh, VibeWorkerSpawnSpec, VibeWorkerTurnResult,
            WorkerReviewVerdict, WorkerSessionId, WorkerState,
        },
    },
};

#[derive(Debug, Clone)]
struct WorkerRecord {
    worker_id: WorkerSessionId,
    flavor: VibeCliFlavor,
    state: WorkerState,
    turns_dispatched: u32,
    active_assignment: Option<AssignmentId>,
    model_resolved: Option<String>,
    persistent_session_ref: Option<String>,
    last_result: Option<VibeWorkerTurnResult>,
    last_review: Option<WorkerReviewVerdict>,
}

impl WorkerRecord {
    fn to_snapshot(&self) -> VibeWorkerSnapshot {
        VibeWorkerSnapshot {
            worker_id: self.worker_id.clone(),
            flavor: self.flavor,
            state: self.state,
            turns_dispatched: self.turns_dispatched,
            active_assignment: self.active_assignment,
            model_resolved: self.model_resolved.clone(),
            persistent_session_ref: self.persistent_session_ref.clone(),
            last_result: self.last_result.clone(),
            last_review: self.last_review,
        }
    }
}

#[derive(Debug)]
struct DirectorState {
    mode: AgentMode,
    config: VibeDirectorConfig,
    next_assignment_id: AssignmentId,
    workers: BTreeMap<WorkerSessionId, WorkerRecord>,
    lifecycle_events: Vec<VibeLifecycleEvent>,
    tool_classes: BTreeMap<String, SchedulingClass>,
}

impl DirectorState {
    fn push_event(&mut self, event: VibeLifecycleEvent) {
        if self.lifecycle_events.len() >= self.config.max_lifecycle_events {
            let _ = self.lifecycle_events.remove(0);
        }
        self.lifecycle_events.push(event);
    }

    fn allocate_assignment_id(&mut self) -> Result<AssignmentId, AdvancedMiddlewareError> {
        let current = self.next_assignment_id;
        self.next_assignment_id = current.checked_next()?;
        Ok(current)
    }

    fn live_worker_count(&self) -> usize {
        self.workers
            .values()
            .filter(|rec| rec.state != WorkerState::Dead)
            .count()
    }
}

/// Read-only director implementing [`oms_sdk::Middleware`] and orchestrating persistent worker
/// sessions over [`VibeWorkerMesh`].
pub struct VibeDirector {
    middleware_id: String,
    module_identity: ModuleIdentity,
    mesh: Arc<dyn VibeWorkerMesh>,
    state: RwLock<DirectorState>,
}

impl fmt::Debug for VibeDirector {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VibeDirector")
            .field("middleware_id", &self.middleware_id)
            .finish_non_exhaustive()
    }
}

impl VibeDirector {
    /// Construct a [`VibeDirector`] wired to a mesh-compatible [`VibeWorkerMesh`].
    pub fn new(
        module_identity: ModuleIdentity,
        mesh: Arc<dyn VibeWorkerMesh>,
        config: VibeDirectorConfig,
    ) -> Result<Self, AdvancedMiddlewareError> {
        config.validate()?;
        Ok(Self {
            middleware_id: "oms/middleware-advanced/vibe-director".to_owned(),
            module_identity,
            mesh,
            state: RwLock::new(DirectorState {
                mode: config.initial_mode,
                config,
                next_assignment_id: AssignmentId::initial(),
                workers: BTreeMap::new(),
                lifecycle_events: Vec::new(),
                tool_classes: default_tool_classes(),
            }),
        })
    }

    /// Return the currently active [`AgentMode`].
    pub fn mode(&self) -> Result<AgentMode, AdvancedMiddlewareError> {
        let guard = self
            .state
            .read()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
        Ok(guard.mode)
    }

    /// Enter [`AgentMode::Vibe`].
    pub fn enter_vibe_mode(&self) -> Result<(), AdvancedMiddlewareError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
        guard.mode = AgentMode::Vibe;
        Ok(())
    }

    /// Transition explicitly to `new_mode`.
    pub fn set_mode(&self, new_mode: AgentMode) -> Result<(), AdvancedMiddlewareError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
        guard.mode = new_mode;
        Ok(())
    }

    /// Register a tool's effective [`SchedulingClass`] from its [`ToolDescriptor`].
    pub fn register_tool_descriptor(
        &self,
        descriptor: &ToolDescriptor,
    ) -> Result<(), AdvancedMiddlewareError> {
        let effective = effective_descriptor_class(descriptor);
        self.register_tool_class(&descriptor.tool_id, effective)
    }

    /// Register a `tool_id -> SchedulingClass` classification used by `before_tool_authorize`.
    pub fn register_tool_class(
        &self,
        tool_id: impl Into<String>,
        class: SchedulingClass,
    ) -> Result<(), AdvancedMiddlewareError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
        guard.tool_classes.insert(tool_id.into(), class);
        Ok(())
    }

    /// Snapshot all recorded [`VibeLifecycleEvent`]s.
    pub fn lifecycle_events(&self) -> Result<Vec<VibeLifecycleEvent>, AdvancedMiddlewareError> {
        let guard = self
            .state
            .read()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
        Ok(guard.lifecycle_events.clone())
    }

    /// Assign a task to a persistent worker session (spawning it on first use or continuing/steering
    /// the existing persistent session on subsequent assignments).
    pub async fn assign_task(
        &self,
        request: VibeAssignRequest,
    ) -> Result<VibeAssignOutcome, AdvancedMiddlewareError> {
        let trimmed_task = request.task.trim();
        if trimmed_task.is_empty() {
            return Err(AdvancedMiddlewareError::InvalidConstraint(
                "vibe_assign requires a non-empty task instruction".to_owned(),
            ));
        }

        let normalized_model_hint = request.validated_model_hint()?;
        let validated_paths = request.validated_allowed_paths()?;

        let (need_spawn, assignment_id, is_running, max_task_bytes) = {
            let mut guard = self
                .state
                .write()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
            if guard.mode != AgentMode::Vibe {
                return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                    "vibe_assign requires `AgentMode::Vibe` (current mode: `{}`)",
                    guard.mode
                )));
            }
            let max_bytes = guard.config.max_task_bytes;
            if request.task.len() > max_bytes {
                return Err(AdvancedMiddlewareError::LimitExceeded {
                    resource: "vibe_task_bytes",
                    max: max_bytes,
                    actual: request.task.len(),
                });
            }

            if let Some(existing) = guard.workers.get(&request.worker_id) {
                if existing.state == WorkerState::Dead {
                    return Err(AdvancedMiddlewareError::InvalidWorkerState {
                        worker_id: request.worker_id.as_str().to_owned(),
                        state: existing.state.as_str().to_owned(),
                        action: "assign".to_owned(),
                    });
                }
                if existing.turns_dispatched >= guard.config.max_assignments_per_worker {
                    return Err(AdvancedMiddlewareError::LimitExceeded {
                        resource: "vibe_assignments_per_worker",
                        max: usize::try_from(guard.config.max_assignments_per_worker)
                            .unwrap_or(usize::MAX),
                        actual: usize::try_from(existing.turns_dispatched.saturating_add(1))
                            .unwrap_or(usize::MAX),
                    });
                }
                let running = existing.state == WorkerState::Running;
                let assignment_id = guard.allocate_assignment_id()?;
                (false, assignment_id, running, max_bytes)
            } else {
                let live_count = guard.live_worker_count();
                if live_count >= guard.config.max_workers {
                    return Err(AdvancedMiddlewareError::WorkerLimitExceeded {
                        max_workers: guard.config.max_workers,
                    });
                }
                let assignment_id = guard.allocate_assignment_id()?;
                guard.workers.insert(
                    request.worker_id.clone(),
                    WorkerRecord {
                        worker_id: request.worker_id.clone(),
                        flavor: request.flavor,
                        state: WorkerState::Starting,
                        turns_dispatched: 0,
                        active_assignment: None,
                        model_resolved: None,
                        persistent_session_ref: None,
                        last_result: None,
                        last_review: None,
                    },
                );
                (true, assignment_id, false, max_bytes)
            }
        };
        let _ = max_task_bytes;

        let mut persistent_session_ref = None;
        if need_spawn {
            let spawn_spec = VibeWorkerSpawnSpec {
                worker_id: request.worker_id.clone(),
                flavor: request.flavor,
                role: request.flavor.bundled_agent_role().to_owned(),
                model_hint: normalized_model_hint,
                initial_task: trimmed_task.to_owned(),
                allow_mutations: true,
                allowed_paths: validated_paths,
            };
            match self.mesh.spawn_worker(spawn_spec).await {
                Ok(info) => {
                    persistent_session_ref.clone_from(&info.persistent_session_ref);
                    let mut guard = self
                        .state
                        .write()
                        .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
                    let Some(rec) = guard.workers.get_mut(&request.worker_id) else {
                        return Err(AdvancedMiddlewareError::WorkerNotFound {
                            worker_id: request.worker_id.as_str().to_owned(),
                        });
                    };
                    if rec.state == WorkerState::Dead {
                        return Err(AdvancedMiddlewareError::InvalidWorkerState {
                            worker_id: request.worker_id.as_str().to_owned(),
                            state: WorkerState::Dead.as_str().to_owned(),
                            action: "assign".to_owned(),
                        });
                    }
                    rec.model_resolved = info.model_resolved;
                    rec.persistent_session_ref = info.persistent_session_ref;
                    guard.push_event(VibeLifecycleEvent::Spawn {
                        worker_id: request.worker_id.clone(),
                        flavor: request.flavor,
                        role: request.flavor.bundled_agent_role().to_owned(),
                    });
                }
                Err(err) => {
                    let mut guard = self
                        .state
                        .write()
                        .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
                    let mut newly_tombstoned = false;
                    if let Some(rec) = guard.workers.get_mut(&request.worker_id) {
                        if rec.state != WorkerState::Dead {
                            rec.state = WorkerState::Dead;
                            rec.active_assignment = None;
                            newly_tombstoned = true;
                        }
                    }
                    if newly_tombstoned {
                        guard.push_event(VibeLifecycleEvent::Tombstone {
                            worker_id: request.worker_id.clone(),
                            reason: VibeTombstoneReason::SpawnFailed,
                        });
                    }
                    return Err(err);
                }
            }
        }

        let dispatch = if is_running {
            VibeWorkerDispatch::SteerTurn {
                assignment_id,
                note: trimmed_task.to_owned(),
            }
        } else {
            VibeWorkerDispatch::StartTurn {
                assignment_id,
                instruction: trimmed_task.to_owned(),
            }
        };

        let ack = self.mesh.dispatch(&request.worker_id, dispatch).await?;

        let (turn_number, session_ref) = {
            let mut guard = self
                .state
                .write()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
            let Some(rec) = guard.workers.get_mut(&request.worker_id) else {
                return Err(AdvancedMiddlewareError::WorkerNotFound {
                    worker_id: request.worker_id.as_str().to_owned(),
                });
            };
            if rec.state == WorkerState::Dead {
                return Err(AdvancedMiddlewareError::InvalidWorkerState {
                    worker_id: request.worker_id.as_str().to_owned(),
                    state: WorkerState::Dead.as_str().to_owned(),
                    action: "assign".to_owned(),
                });
            }
            rec.state = WorkerState::Running;
            rec.turns_dispatched = rec.turns_dispatched.saturating_add(1);
            rec.active_assignment = Some(assignment_id);
            let turn_num = rec.turns_dispatched;
            let sref = persistent_session_ref.or_else(|| rec.persistent_session_ref.clone());
            guard.push_event(VibeLifecycleEvent::TurnStarted {
                worker_id: request.worker_id.clone(),
                assignment_id,
                turn: turn_num,
            });
            (turn_num, sref)
        };

        Ok(VibeAssignOutcome {
            worker_id: request.worker_id,
            assignment_id,
            spawned_new_worker: need_spawn,
            dispatch_mode: ack.mode,
            turn_number,
            persistent_session_ref: session_ref,
        })
    }

    /// Poll settled worker results from the mesh and return a fresh [`VibeStatusReport`].
    pub async fn status(
        &self,
        filter_worker: Option<&WorkerSessionId>,
    ) -> Result<VibeStatusReport, AdvancedMiddlewareError> {
        let targets: Vec<WorkerSessionId> = {
            let guard = self
                .state
                .read()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
            if let Some(target) = filter_worker {
                let Some(rec) = guard.workers.get(target) else {
                    return Err(AdvancedMiddlewareError::WorkerNotFound {
                        worker_id: target.as_str().to_owned(),
                    });
                };
                if rec.state == WorkerState::Dead {
                    Vec::new()
                } else {
                    vec![target.clone()]
                }
            } else {
                guard
                    .workers
                    .values()
                    .filter(|rec| rec.state != WorkerState::Dead)
                    .map(|rec| rec.worker_id.clone())
                    .collect()
            }
        };

        for worker_id in targets {
            if let Some(result) = self.mesh.poll_result(&worker_id).await? {
                let mut guard = self
                    .state
                    .write()
                    .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
                if let Some(rec) = guard.workers.get_mut(&worker_id) {
                    if rec.state == WorkerState::Dead {
                        continue;
                    }
                    let assignment_id = result.assignment_id;
                    let status = result.status;
                    rec.state = match status {
                        VibeTurnStatus::Completed => WorkerState::AwaitingReview,
                        VibeTurnStatus::Failed | VibeTurnStatus::Cancelled => WorkerState::Idle,
                    };
                    rec.active_assignment = None;
                    rec.last_result = Some(result);
                    guard.push_event(VibeLifecycleEvent::TurnSettled {
                        worker_id: worker_id.clone(),
                        assignment_id,
                        status,
                    });
                }
            }
        }

        let guard = self
            .state
            .read()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
        let mut workers = Vec::new();
        for rec in guard.workers.values() {
            if filter_worker.is_none_or(|wanted| *wanted == rec.worker_id) {
                workers.push(rec.to_snapshot());
            }
        }
        let live_worker_count = guard.live_worker_count();
        let dead_worker_count = guard.workers.len().saturating_sub(live_worker_count);

        Ok(VibeStatusReport {
            mode: guard.mode,
            live_worker_count,
            dead_worker_count,
            workers,
        })
    }

    /// Record a director review verdict on a worker's completed assignment.
    ///
    /// - [`WorkerReviewVerdict::Approved`]: transitions worker to `Idle` (or terminates if
    ///   `terminate_worker` is `true`).
    /// - [`WorkerReviewVerdict::ChangesRequested`]: requires non-empty feedback and dispatches a
    ///   follow-up revision turn to the same persistent worker session!
    /// - [`WorkerReviewVerdict::Rejected`]: marks rejected and optionally terminates the worker.
    pub async fn review(
        &self,
        request: VibeReviewRequest,
    ) -> Result<VibeReviewOutcome, AdvancedMiddlewareError> {
        // Poll latest state first so freshly completed work is visible before reviewing.
        let _ = self.status(Some(&request.worker_id)).await?;

        let (worker_flavor, max_task_bytes) = {
            let guard = self
                .state
                .read()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
            let Some(rec) = guard.workers.get(&request.worker_id) else {
                return Err(AdvancedMiddlewareError::WorkerNotFound {
                    worker_id: request.worker_id.as_str().to_owned(),
                });
            };
            if rec.state == WorkerState::Dead {
                return Err(AdvancedMiddlewareError::InvalidWorkerState {
                    worker_id: request.worker_id.as_str().to_owned(),
                    state: rec.state.as_str().to_owned(),
                    action: "review".to_owned(),
                });
            }
            (rec.flavor, guard.config.max_task_bytes)
        };

        if let Some(feedback) = &request.feedback {
            if feedback.len() > max_task_bytes {
                return Err(AdvancedMiddlewareError::LimitExceeded {
                    resource: "vibe_review_feedback_bytes",
                    max: max_task_bytes,
                    actual: feedback.len(),
                });
            }
        }

        if request.verdict == WorkerReviewVerdict::ChangesRequested {
            let feedback_text = request
                .feedback
                .as_deref()
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .ok_or_else(|| {
                    AdvancedMiddlewareError::InvalidConstraint(
                        "`changes_requested` review verdict requires non-empty feedback".to_owned(),
                    )
                })?;

            let follow_up = self
                .assign_task(VibeAssignRequest {
                    worker_id: request.worker_id.clone(),
                    flavor: worker_flavor,
                    task: format!("Review changes requested: {feedback_text}"),
                    model_hint: None,
                    allowed_paths: Vec::new(),
                })
                .await?;

            {
                let mut guard = self
                    .state
                    .write()
                    .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
                let Some(rec) = guard.workers.get_mut(&request.worker_id) else {
                    return Err(AdvancedMiddlewareError::WorkerNotFound {
                        worker_id: request.worker_id.as_str().to_owned(),
                    });
                };
                if rec.state == WorkerState::Dead {
                    return Err(AdvancedMiddlewareError::InvalidWorkerState {
                        worker_id: request.worker_id.as_str().to_owned(),
                        state: WorkerState::Dead.as_str().to_owned(),
                        action: "review".to_owned(),
                    });
                }
                rec.last_review = Some(WorkerReviewVerdict::ChangesRequested);
                guard.push_event(VibeLifecycleEvent::ReviewRecorded {
                    worker_id: request.worker_id.clone(),
                    verdict: WorkerReviewVerdict::ChangesRequested,
                });
            }

            return Ok(VibeReviewOutcome {
                worker_id: request.worker_id,
                verdict: WorkerReviewVerdict::ChangesRequested,
                resulting_state: WorkerState::Running,
                follow_up_assignment: Some(follow_up.assignment_id),
                terminated: false,
            });
        }

        if request.terminate_worker {
            let _ = self
                .kill_worker(&request.worker_id, request.verdict.as_str())
                .await?;
            let mut guard = self
                .state
                .write()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
            if let Some(rec) = guard.workers.get_mut(&request.worker_id) {
                rec.last_review = Some(request.verdict);
            }
            guard.push_event(VibeLifecycleEvent::ReviewRecorded {
                worker_id: request.worker_id.clone(),
                verdict: request.verdict,
            });
            return Ok(VibeReviewOutcome {
                worker_id: request.worker_id,
                verdict: request.verdict,
                resulting_state: WorkerState::Dead,
                follow_up_assignment: None,
                terminated: true,
            });
        }

        let mut guard = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
        let Some(rec) = guard.workers.get_mut(&request.worker_id) else {
            return Err(AdvancedMiddlewareError::WorkerNotFound {
                worker_id: request.worker_id.as_str().to_owned(),
            });
        };
        if rec.state == WorkerState::Dead {
            return Err(AdvancedMiddlewareError::InvalidWorkerState {
                worker_id: request.worker_id.as_str().to_owned(),
                state: WorkerState::Dead.as_str().to_owned(),
                action: "review".to_owned(),
            });
        }
        rec.last_review = Some(request.verdict);
        rec.state = WorkerState::Idle;
        rec.active_assignment = None;
        guard.push_event(VibeLifecycleEvent::ReviewRecorded {
            worker_id: request.worker_id.clone(),
            verdict: request.verdict,
        });

        Ok(VibeReviewOutcome {
            worker_id: request.worker_id,
            verdict: request.verdict,
            resulting_state: WorkerState::Idle,
            follow_up_assignment: None,
            terminated: false,
        })
    }

    /// Terminate a persistent worker session and record a `Tombstone` lifecycle event.
    ///
    /// Idempotent for workers already in [`WorkerState::Dead`] (including `SpawnFailed`
    /// tombstones): does not invoke the mesh again or emit duplicate `Tombstone` events.
    pub async fn kill_worker(
        &self,
        worker_id: &WorkerSessionId,
        reason: &str,
    ) -> Result<VibeKillOutcome, AdvancedMiddlewareError> {
        {
            let guard = self
                .state
                .read()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
            let Some(rec) = guard.workers.get(worker_id) else {
                return Err(AdvancedMiddlewareError::WorkerNotFound {
                    worker_id: worker_id.as_str().to_owned(),
                });
            };
            if rec.state == WorkerState::Dead {
                return Ok(VibeKillOutcome {
                    worker_id: worker_id.clone(),
                    cancelled_in_flight: false,
                });
            }
        }

        let cancelled_in_flight = self.mesh.terminate_worker(worker_id, reason).await?;

        let mut guard = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
        let mut newly_tombstoned = false;
        if let Some(rec) = guard.workers.get_mut(worker_id) {
            if rec.state != WorkerState::Dead {
                rec.state = WorkerState::Dead;
                rec.active_assignment = None;
                newly_tombstoned = true;
            }
        }
        if newly_tombstoned {
            let tombstone_reason = if reason == "mode-exit" {
                VibeTombstoneReason::ModeExit
            } else {
                VibeTombstoneReason::ExplicitKill
            };
            guard.push_event(VibeLifecycleEvent::Tombstone {
                worker_id: worker_id.clone(),
                reason: tombstone_reason,
            });
        }

        Ok(VibeKillOutcome {
            worker_id: worker_id.clone(),
            cancelled_in_flight,
        })
    }

    /// Exit [`AgentMode::Vibe`], terminating all live workers cleanly and returning to
    /// [`AgentMode::Normal`].
    pub async fn exit_vibe_mode(&self) -> Result<Vec<WorkerSessionId>, AdvancedMiddlewareError> {
        let live_ids: Vec<WorkerSessionId> = {
            let guard = self
                .state
                .read()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
            guard
                .workers
                .values()
                .filter(|rec| rec.state != WorkerState::Dead)
                .map(|rec| rec.worker_id.clone())
                .collect()
        };

        for worker_id in &live_ids {
            let _ = self.kill_worker(worker_id, "mode-exit").await?;
        }
        self.set_mode(AgentMode::Normal)?;
        Ok(live_ids)
    }

    /// Execute a parsed `/vibe` [`VibeCommand`].
    pub async fn execute_command(
        &self,
        command: VibeCommand,
    ) -> Result<VibeCommandOutcome, AdvancedMiddlewareError> {
        match command {
            VibeCommand::Enter => {
                self.enter_vibe_mode()?;
                Ok(VibeCommandOutcome {
                    mode: AgentMode::Vibe,
                    message: "Entered Vibe director mode (read-only director; delegate mutations via `vibe_assign`).".to_owned(),
                    status: None,
                })
            }
            VibeCommand::Exit => {
                let killed = self.exit_vibe_mode().await?;
                Ok(VibeCommandOutcome {
                    mode: AgentMode::Normal,
                    message: format!(
                        "Exited Vibe mode and terminated {} live worker(s).",
                        killed.len()
                    ),
                    status: None,
                })
            }
            VibeCommand::Status { worker_id } => {
                let report = self.status(worker_id.as_ref()).await?;
                let message = format!(
                    "Vibe mode `{}`: {} live worker(s), {} terminated.",
                    report.mode, report.live_worker_count, report.dead_worker_count
                );
                Ok(VibeCommandOutcome {
                    mode: report.mode,
                    message,
                    status: Some(report),
                })
            }
            VibeCommand::Assign {
                worker_id,
                flavor,
                task,
            } => {
                let outcome = self
                    .assign_task(VibeAssignRequest {
                        worker_id,
                        flavor,
                        task,
                        model_hint: None,
                        allowed_paths: Vec::new(),
                    })
                    .await?;
                Ok(VibeCommandOutcome {
                    mode: self.mode()?,
                    message: format!(
                        "Assigned `{}` to worker `{}` (turn {}, {:?}).",
                        outcome.assignment_id,
                        outcome.worker_id,
                        outcome.turn_number,
                        outcome.dispatch_mode
                    ),
                    status: None,
                })
            }
            VibeCommand::Review {
                worker_id,
                verdict,
                feedback,
            } => {
                let outcome = self
                    .review(VibeReviewRequest {
                        worker_id,
                        verdict,
                        feedback,
                        terminate_worker: false,
                    })
                    .await?;
                Ok(VibeCommandOutcome {
                    mode: self.mode()?,
                    message: format!(
                        "Recorded `{}` review for worker `{}` (state: `{}`).",
                        outcome.verdict.as_str(),
                        outcome.worker_id,
                        outcome.resulting_state.as_str()
                    ),
                    status: None,
                })
            }
            VibeCommand::Kill { worker_id } => {
                let outcome = self.kill_worker(&worker_id, "explicit-kill").await?;
                Ok(VibeCommandOutcome {
                    mode: self.mode()?,
                    message: format!(
                        "Terminated worker `{}` (cancelled_in_flight={}).",
                        outcome.worker_id, outcome.cancelled_in_flight
                    ),
                    status: None,
                })
            }
        }
    }
}

#[async_trait]
impl Middleware for VibeDirector {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        let (mode, class) = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("vibe director lock poisoned".to_owned()))?;
            let class = classify_tool_invocation(&guard.tool_classes, invocation);
            (guard.mode, class)
        };

        match mode {
            AgentMode::Vibe => {
                // Canonical Vibe orchestration tools are allowed on the director ONLY when they
                // carry no direct workspace-mutation, process-spawn, network, or secret grants.
                if VIBE_DIRECTOR_TOOL_IDS.contains(&invocation.tool_id.as_str()) {
                    let has_forbidden_cap = invocation
                        .granted_capabilities
                        .iter()
                        .any(capability_grants_direct_mutation_or_exec);
                    if has_forbidden_cap {
                        return Ok(MiddlewareProposal::DenyEffect {
                            reason: format!(
                                "Vibe director denies `{}` carrying direct write/exec/network/secret capability grants",
                                redact_sensitive_text(&invocation.tool_id)
                            ),
                            hard_denial: true,
                        });
                    }
                    return Ok(MiddlewareProposal::AllowUnchanged);
                }

                match class {
                    SchedulingClass::Read => Ok(MiddlewareProposal::AllowUnchanged),
                    SchedulingClass::Write | SchedulingClass::Exec => {
                        Ok(MiddlewareProposal::DenyEffect {
                            reason: format!(
                                "Vibe mode director is strictly read-only and denies {:?} tool `{}`; delegate file mutations or commands to a persistent worker via `vibe_assign`",
                                class,
                                redact_sensitive_text(&invocation.tool_id)
                            ),
                            hard_denial: true,
                        })
                    }
                }
            }
            AgentMode::Plan | AgentMode::Prewalk => match class {
                SchedulingClass::Read => Ok(MiddlewareProposal::AllowUnchanged),
                SchedulingClass::Write | SchedulingClass::Exec => {
                    Ok(MiddlewareProposal::DenyEffect {
                        reason: format!(
                            "{mode} mode denies {:?} tool `{}` (read-only mode)",
                            class,
                            redact_sensitive_text(&invocation.tool_id)
                        ),
                        hard_denial: true,
                    })
                }
            },
            AgentMode::Normal | AgentMode::Goal => Ok(MiddlewareProposal::AllowUnchanged),
        }
    }

    async fn contribute_prompt(
        &self,
        _session_id: SessionId,
        _branch_id: BranchId,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let mode = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("vibe director lock poisoned".to_owned()))?;
            guard.mode
        };
        if mode != AgentMode::Vibe {
            return Ok(Vec::new());
        }

        let text = "Active mode: VIBE DIRECTOR. You are strictly read-only: inspect code and architecture using read-only tools, delegate every file edit or shell execution to persistent worker sessions via `vibe_assign`, monitor progress with `vibe_status`, and evaluate deliverables with `vibe_review`.";
        let digest = ContentDigest::sha256_of(text.as_bytes());
        let short_hex = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
        let blob = BlobRef::new(format!("blob:vibe:director:{short_hex}"))?;
        let cost = u64::try_from(text.len())
            .unwrap_or(u64::MAX)
            .div_ceil(4)
            .saturating_add(4);

        Ok(vec![PromptContribution {
            module_identity: self.module_identity.clone(),
            contribution_id: format!("vibe-director-{short_hex}"),
            placement: PromptRegion::SystemInstructions,
            trust_class: TrustClass::TrustedStatic,
            priority: 100,
            scope: scope.clone(),
            content_ref: blob,
            estimated_cost: cost,
            provenance: "vibe_director:read_only_mode".to_owned(),
        }])
    }
}
