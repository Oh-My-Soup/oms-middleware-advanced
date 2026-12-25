//! [`VibeDirector`] (`AgentMode::Vibe`) implementing [`oms_sdk::Middleware`]: enforces strict
//! read-only tool gating on the director while orchestrating persistent worker sessions across
//! `vibe_assign`, `vibe_status`, `vibe_review`, and `/vibe`.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, RwLock},
};

use oms_contracts::{ModuleIdentity, SchedulingClass, ToolDescriptor};

use crate::{
    error::AdvancedMiddlewareError,
    tool_class::{default_tool_classes, effective_descriptor_class},
    vibe::{
        director_types::{
            VibeAssignOutcome, VibeAssignRequest, VibeCommandOutcome, VibeDirectorConfig,
            VibeKillOutcome, VibeReviewOutcome, VibeReviewRequest, VibeStatusReport,
            VibeWorkerSnapshot,
        },
        mode::{AgentMode, VibeCliFlavor, VibeCommand},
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
    in_flight_assignments: u32,
    kill_requested: Option<VibeTombstoneReason>,
    active_assignment: Option<AssignmentId>,
    model_resolved: Option<String>,
    persistent_session_ref: Option<String>,
    last_result: Option<VibeWorkerTurnResult>,
    last_review: Option<WorkerReviewVerdict>,
}

struct AssignmentReservation<'a> {
    director: &'a VibeDirector,
    worker_id: WorkerSessionId,
    active: bool,
}

impl<'a> AssignmentReservation<'a> {
    fn new(director: &'a VibeDirector, worker_id: WorkerSessionId) -> Self {
        Self {
            director,
            worker_id,
            active: true,
        }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for AssignmentReservation<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if let Ok(mut guard) = self.director.state.write() {
            if let Some(rec) = guard.workers.get_mut(&self.worker_id) {
                rec.in_flight_assignments = rec.in_flight_assignments.saturating_sub(1);
            }
        }
    }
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
pub(super) struct DirectorState {
    pub(super) mode: AgentMode,
    config: VibeDirectorConfig,
    next_assignment_id: AssignmentId,
    workers: BTreeMap<WorkerSessionId, WorkerRecord>,
    lifecycle_events: Vec<VibeLifecycleEvent>,
    pub(super) tool_classes: BTreeMap<String, SchedulingClass>,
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
    pub(super) middleware_id: String,
    pub(super) module_identity: ModuleIdentity,
    mesh: Arc<dyn VibeWorkerMesh>,
    pub(super) state: RwLock<DirectorState>,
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

        let (need_spawn, assignment_id, is_running) = {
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
                if matches!(existing.state, WorkerState::Dead | WorkerState::Starting)
                    || existing.kill_requested.is_some()
                {
                    let reported_state = if existing.kill_requested.is_some() {
                        WorkerState::Dead.as_str()
                    } else {
                        existing.state.as_str()
                    };
                    return Err(AdvancedMiddlewareError::InvalidWorkerState {
                        worker_id: request.worker_id.as_str().to_owned(),
                        state: reported_state.to_owned(),
                        action: "assign".to_owned(),
                    });
                }
                let reserved = existing
                    .turns_dispatched
                    .saturating_add(existing.in_flight_assignments);
                if reserved >= guard.config.max_assignments_per_worker {
                    return Err(AdvancedMiddlewareError::LimitExceeded {
                        resource: "vibe_assignments_per_worker",
                        max: usize::try_from(guard.config.max_assignments_per_worker)
                            .unwrap_or(usize::MAX),
                        actual: usize::try_from(reserved.saturating_add(1)).unwrap_or(usize::MAX),
                    });
                }
                let running =
                    existing.state == WorkerState::Running || existing.in_flight_assignments > 0;
                let assignment_id = guard.allocate_assignment_id()?;
                if let Some(rec) = guard.workers.get_mut(&request.worker_id) {
                    rec.in_flight_assignments = rec.in_flight_assignments.saturating_add(1);
                }
                (false, assignment_id, running)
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
                        in_flight_assignments: 1,
                        kill_requested: None,
                        active_assignment: None,
                        model_resolved: None,
                        persistent_session_ref: None,
                        last_result: None,
                        last_review: None,
                    },
                );
                (true, assignment_id, false)
            }
        };
        let mut reservation = AssignmentReservation::new(self, request.worker_id.clone());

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
                    let abort_cleanup = {
                        let mut guard = self
                            .state
                            .write()
                            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
                        let mode = guard.mode;
                        let Some(rec) = guard.workers.get_mut(&request.worker_id) else {
                            return Err(AdvancedMiddlewareError::WorkerNotFound {
                                worker_id: request.worker_id.as_str().to_owned(),
                            });
                        };
                        if rec.state == WorkerState::Dead
                            || rec.kill_requested.is_some()
                            || mode != AgentMode::Vibe
                        {
                            Some(rec.kill_requested.unwrap_or(if mode == AgentMode::Vibe {
                                VibeTombstoneReason::ExplicitKill
                            } else {
                                VibeTombstoneReason::ModeExit
                            }))
                        } else {
                            rec.state = WorkerState::Idle;
                            rec.model_resolved = info.model_resolved;
                            rec.persistent_session_ref = info.persistent_session_ref;
                            guard.push_event(VibeLifecycleEvent::Spawn {
                                worker_id: request.worker_id.clone(),
                                flavor: request.flavor,
                                role: request.flavor.bundled_agent_role().to_owned(),
                            });
                            None
                        }
                    };
                    if let Some(reason) = abort_cleanup {
                        self.terminate_leaked_worker(&request.worker_id, reason)
                            .await?;
                        return Err(AdvancedMiddlewareError::InvalidWorkerState {
                            worker_id: request.worker_id.as_str().to_owned(),
                            state: WorkerState::Dead.as_str().to_owned(),
                            action: "assign".to_owned(),
                        });
                    }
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

        let post_dispatch = {
            let mut guard = self
                .state
                .write()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
            let mode = guard.mode;
            let Some(rec) = guard.workers.get_mut(&request.worker_id) else {
                return Err(AdvancedMiddlewareError::WorkerNotFound {
                    worker_id: request.worker_id.as_str().to_owned(),
                });
            };
            if rec.state == WorkerState::Dead
                || rec.kill_requested.is_some()
                || mode != AgentMode::Vibe
            {
                Err(rec.kill_requested.unwrap_or(if mode == AgentMode::Vibe {
                    VibeTombstoneReason::ExplicitKill
                } else {
                    VibeTombstoneReason::ModeExit
                }))
            } else {
                rec.state = WorkerState::Running;
                rec.turns_dispatched = rec.turns_dispatched.saturating_add(1);
                rec.in_flight_assignments = rec.in_flight_assignments.saturating_sub(1);
                reservation.disarm();
                rec.active_assignment = Some(assignment_id);
                let turn_num = rec.turns_dispatched;
                let sref = persistent_session_ref.or_else(|| rec.persistent_session_ref.clone());
                guard.push_event(VibeLifecycleEvent::TurnStarted {
                    worker_id: request.worker_id.clone(),
                    assignment_id,
                    turn: turn_num,
                });
                Ok((turn_num, sref))
            }
        };
        let (turn_number, session_ref) = match post_dispatch {
            Ok(outcome) => outcome,
            Err(reason) => {
                self.terminate_leaked_worker(&request.worker_id, reason)
                    .await?;
                return Err(AdvancedMiddlewareError::InvalidWorkerState {
                    worker_id: request.worker_id.as_str().to_owned(),
                    state: WorkerState::Dead.as_str().to_owned(),
                    action: "assign".to_owned(),
                });
            }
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
                if matches!(rec.state, WorkerState::Dead | WorkerState::Starting) {
                    Vec::new()
                } else {
                    vec![target.clone()]
                }
            } else {
                guard
                    .workers
                    .values()
                    .filter(|rec| !matches!(rec.state, WorkerState::Dead | WorkerState::Starting))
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
            if matches!(rec.state, WorkerState::Dead | WorkerState::Starting)
                || rec.kill_requested.is_some()
            {
                let reported_state = if rec.kill_requested.is_some() {
                    WorkerState::Dead.as_str()
                } else {
                    rec.state.as_str()
                };
                return Err(AdvancedMiddlewareError::InvalidWorkerState {
                    worker_id: request.worker_id.as_str().to_owned(),
                    state: reported_state.to_owned(),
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
        let tombstone_reason = if reason == "mode-exit" {
            VibeTombstoneReason::ModeExit
        } else {
            VibeTombstoneReason::ExplicitKill
        };
        let was_starting = {
            let mut guard = self
                .state
                .write()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
            let Some(rec) = guard.workers.get_mut(worker_id) else {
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
            rec.kill_requested = Some(tombstone_reason);
            rec.state == WorkerState::Starting
        };

        let cancelled_in_flight = match self.mesh.terminate_worker(worker_id, reason).await {
            Ok(cancelled) => cancelled,
            Err(AdvancedMiddlewareError::WorkerNotFound { .. }) if was_starting => false,
            Err(err) => return Err(err),
        };

        self.mark_worker_dead(worker_id, tombstone_reason)?;

        Ok(VibeKillOutcome {
            worker_id: worker_id.clone(),
            cancelled_in_flight,
        })
    }

    async fn terminate_leaked_worker(
        &self,
        worker_id: &WorkerSessionId,
        reason: VibeTombstoneReason,
    ) -> Result<(), AdvancedMiddlewareError> {
        let label = match reason {
            VibeTombstoneReason::ModeExit => "mode-exit",
            _ => "explicit-kill",
        };
        drop(self.mesh.terminate_worker(worker_id, label).await);
        self.mark_worker_dead(worker_id, reason)
    }

    fn mark_worker_dead(
        &self,
        worker_id: &WorkerSessionId,
        tombstone_reason: VibeTombstoneReason,
    ) -> Result<(), AdvancedMiddlewareError> {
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
            guard.push_event(VibeLifecycleEvent::Tombstone {
                worker_id: worker_id.clone(),
                reason: tombstone_reason,
            });
        }
        Ok(())
    }

    /// Exit [`AgentMode::Vibe`], transitioning immediately to [`AgentMode::Normal`] and
    /// terminating all live workers cleanly without permitting concurrent spawns to escape.
    pub async fn exit_vibe_mode(&self) -> Result<Vec<WorkerSessionId>, AdvancedMiddlewareError> {
        let live_ids: Vec<WorkerSessionId> = {
            let mut guard = self
                .state
                .write()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("vibe_director"))?;
            guard.mode = AgentMode::Normal;
            let mut ids = Vec::new();
            for rec in guard.workers.values_mut() {
                if rec.state != WorkerState::Dead {
                    rec.kill_requested = Some(VibeTombstoneReason::ModeExit);
                    ids.push(rec.worker_id.clone());
                }
            }
            ids
        };

        for worker_id in &live_ids {
            let _ = self.kill_worker(worker_id, "mode-exit").await?;
        }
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
