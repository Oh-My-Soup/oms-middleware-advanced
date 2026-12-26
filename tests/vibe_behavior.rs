//! Behavioral integration tests for the `vibe` read-only director middleware, persistent worker
//! orchestration, Vibe Slot 3 tools, and `/vibe` slash commands.

#![cfg(feature = "vibe")]

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, BranchId, CapabilitySpec, ContentDigest, ExecutionContextScope, LogicalCallId,
    MiddlewareProposal, ModuleId, ModuleIdentity, ModuleTransport, PublisherId, ResourceHandleId,
    SessionId, StoreTrustRootId, TargetTriple, ToolInvocation, TurnId,
};
use oms_middleware_advanced::{
    AdvancedMiddlewareError, AgentMode, AssignmentId, InMemoryWorkerMesh,
    MAX_VIBE_ALLOWED_PATH_BYTES, MAX_VIBE_ALLOWED_PATHS, MAX_VIBE_MODEL_HINT_BYTES,
    REDACTED_PLACEHOLDER, VibeAssignRequest, VibeCliFlavor, VibeCommand, VibeDirector,
    VibeDirectorConfig, VibeDispatchAck, VibeDispatchMode, VibeLifecycleEvent, VibeReviewRequest,
    VibeTombstoneReason, VibeTurnStatus, VibeWorkerDispatch, VibeWorkerExecutor, VibeWorkerMesh,
    VibeWorkerSpawnSpec, VibeWorkerTurnResult, WorkerReviewVerdict, WorkerRuntimeInfo,
    WorkerSessionId, WorkerState, create_vibe_tools, parse_vibe_command,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, Middleware, ProgressReporter, SdkError,
    ToolExecutionContext,
};
use tokio::sync::Notify;

fn sample_identity() -> ModuleIdentity {
    ModuleIdentity {
        store_trust_root_id: StoreTrustRootId::new("trust-root-test").unwrap(),
        publisher_id: PublisherId::new("oms-dev").unwrap(),
        module_id: ModuleId::new("oms/middleware-advanced").unwrap(),
        version: semver::Version::new(0, 1, 0),
        target_triple: TargetTriple::new("x86_64-unknown-linux-gnu").unwrap(),
        transport: ModuleTransport::StaticRust,
        artifact_digest: ArtifactDigest::sha256_of(b"test-vibe"),
    }
}

fn tool_ctx() -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("unit-test")),
        progress: ProgressReporter::noop(LogicalCallId::initial()),
        cancel: CancelSignal::never(),
        earlier_settled: EarlierSettled::default(),
    }
}

fn make_invocation(
    tool_id: &str,
    arguments_json: serde_json::Value,
    caps: Vec<CapabilitySpec>,
) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::initial(),
        tool_id: tool_id.to_owned(),
        arguments_json,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: None,
        granted_capabilities: caps,
    }
}

struct RecordingWorkerExecutor {
    dispatches: Mutex<Vec<(String, u32, String)>>,
}

impl RecordingWorkerExecutor {
    fn new() -> Self {
        Self {
            dispatches: Mutex::new(Vec::new()),
        }
    }

    fn dispatches(&self) -> Vec<(String, u32, String)> {
        self.dispatches.lock().unwrap().clone()
    }
}

#[async_trait]
impl VibeWorkerExecutor for RecordingWorkerExecutor {
    async fn run_turn(
        &self,
        worker_id: &WorkerSessionId,
        _flavor: VibeCliFlavor,
        turn_index: u32,
        assignment_id: AssignmentId,
        instruction: &str,
        allowed_paths: &[String],
    ) -> Result<VibeWorkerTurnResult, AdvancedMiddlewareError> {
        self.dispatches.lock().unwrap().push((
            worker_id.as_str().to_owned(),
            turn_index,
            instruction.to_owned(),
        ));
        let modified = if allowed_paths.is_empty() {
            vec![format!("src/{}_turn_{turn_index}.rs", worker_id.as_str())]
        } else {
            allowed_paths.to_vec()
        };
        Ok(VibeWorkerTurnResult {
            assignment_id,
            status: VibeTurnStatus::Completed,
            summary: format!("Worker `{worker_id}` completed turn {turn_index}"),
            modified_files: modified,
            diff_digest: Some(ContentDigest::sha256_of(instruction.as_bytes())),
            tool_calls_executed: 3,
        })
    }
}

#[tokio::test]
async fn vibe_director_enforces_read_only_and_denies_write_exec_and_unregistered_tools() {
    let mesh = Arc::new(InMemoryWorkerMesh::default());
    let director =
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap();
    assert_eq!(director.mode().unwrap(), AgentMode::Vibe);

    for denied_tool in [
        "write_file",
        "edit_file",
        "patch_file",
        "delete_file",
        "shell",
        "bash",
        "run_command",
        "unknown_custom_mutator",
    ] {
        let proposal = director
            .before_tool_authorize(&make_invocation(denied_tool, serde_json::json!({}), vec![]))
            .await
            .unwrap();
        assert!(
            matches!(
                proposal,
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "expected VibeDirector to hard-deny `{denied_tool}`, got `{proposal:?}`"
        );
    }
}

#[tokio::test]
async fn vibe_director_allows_read_tools_and_vibe_orchestration_tools_while_blocking_spoofed_caps()
{
    let mesh = Arc::new(InMemoryWorkerMesh::default());
    let director =
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap();

    // Ordinary read tools are permitted.
    for read_tool in ["read_file", "grep", "glob", "list_dir", "git_diff"] {
        let proposal = director
            .before_tool_authorize(&make_invocation(read_tool, serde_json::json!({}), vec![]))
            .await
            .unwrap();
        assert_eq!(proposal, MiddlewareProposal::AllowUnchanged);
    }

    // Canonical vibe director orchestration tools with SessionRead/SessionAppend are permitted.
    for (tool_id, cap) in [
        (
            "vibe_assign",
            CapabilitySpec::SessionAppend {
                session_scope: None,
            },
        ),
        (
            "vibe_status",
            CapabilitySpec::SessionRead {
                session_scope: None,
            },
        ),
        (
            "vibe_review",
            CapabilitySpec::SessionAppend {
                session_scope: None,
            },
        ),
    ] {
        let proposal = director
            .before_tool_authorize(&make_invocation(tool_id, serde_json::json!({}), vec![cap]))
            .await
            .unwrap();
        assert_eq!(proposal, MiddlewareProposal::AllowUnchanged);
    }

    // Anti-spoofing: read_file OR vibe_assign carrying FsWrite or ProcessSpawn MUST be denied!
    let fs_write = CapabilitySpec::FsWrite {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        subpath: None,
        max_write_bytes: None,
    };
    let spoofed_read = director
        .before_tool_authorize(&make_invocation(
            "read_file",
            serde_json::json!({}),
            vec![fs_write.clone()],
        ))
        .await
        .unwrap();
    assert!(matches!(
        spoofed_read,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    let spoofed_assign = director
        .before_tool_authorize(&make_invocation(
            "vibe_assign",
            serde_json::json!({}),
            vec![fs_write],
        ))
        .await
        .unwrap();
    assert!(matches!(
        spoofed_assign,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));
}

#[tokio::test]
async fn vibe_director_delegates_mutations_to_persistent_worker_across_multiple_turns() {
    let executor = Arc::new(RecordingWorkerExecutor::new());
    let mesh = Arc::new(InMemoryWorkerMesh::with_executor(Arc::clone(&executor) as _));
    let director =
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap();

    let worker_id = WorkerSessionId::new("worker-edit").unwrap();
    let first = director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Good,
            task: "Implement atomic file writer in src/writer.rs".to_owned(),
            model_hint: None,
            allowed_paths: vec!["src/writer.rs".to_owned()],
        })
        .await
        .unwrap();
    assert!(first.spawned_new_worker);
    assert_eq!(first.turn_number, 1);
    assert_eq!(first.dispatch_mode, VibeDispatchMode::StartedTurn);
    assert_eq!(
        first.persistent_session_ref.as_deref(),
        Some("agent://local/worker-edit")
    );

    // Polling status transitions the settled turn to AwaitingReview and surfaces modified files.
    let status = director.status(Some(&worker_id)).await.unwrap();
    assert_eq!(status.live_worker_count, 1);
    assert_eq!(status.workers[0].state, WorkerState::AwaitingReview);
    assert_eq!(
        status.workers[0]
            .last_result
            .as_ref()
            .unwrap()
            .modified_files,
        vec!["src/writer.rs"]
    );

    // Second assignment reuses the SAME persistent worker session without respawning.
    let second = director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Good,
            task: "Add integration tests for atomic writer".to_owned(),
            model_hint: None,
            allowed_paths: vec!["tests/writer.rs".to_owned()],
        })
        .await
        .unwrap();
    assert!(!second.spawned_new_worker);
    assert_eq!(second.turn_number, 2);
    assert!(second.assignment_id > first.assignment_id);

    let dispatches = executor.dispatches();
    assert_eq!(dispatches.len(), 2);
    assert_eq!(dispatches[0].0, "worker-edit");
    assert_eq!(dispatches[0].1, 1);
    assert_eq!(dispatches[1].1, 2);
}

#[tokio::test]
async fn vibe_director_review_changes_requested_dispatches_revision_and_approval_settles_worker() {
    let executor = Arc::new(RecordingWorkerExecutor::new());
    let mesh = Arc::new(InMemoryWorkerMesh::with_executor(Arc::clone(&executor) as _));
    let director =
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap();

    let worker_id = WorkerSessionId::new("worker-api").unwrap();
    director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Add /health endpoint".to_owned(),
            model_hint: None,
            allowed_paths: vec!["src/health.rs".to_owned()],
        })
        .await
        .unwrap();

    // ChangesRequested without feedback fails closed.
    let missing_feedback = director
        .review(VibeReviewRequest {
            worker_id: worker_id.clone(),
            verdict: WorkerReviewVerdict::ChangesRequested,
            feedback: None,
            terminate_worker: false,
        })
        .await
        .unwrap_err();
    assert!(matches!(
        missing_feedback,
        AdvancedMiddlewareError::InvalidConstraint(_)
    ));

    // ChangesRequested with feedback dispatches a revision turn to the same persistent worker.
    let revision = director
        .review(VibeReviewRequest {
            worker_id: worker_id.clone(),
            verdict: WorkerReviewVerdict::ChangesRequested,
            feedback: Some("Include readiness status and zero-alloc serialization".to_owned()),
            terminate_worker: false,
        })
        .await
        .unwrap();
    assert_eq!(revision.resulting_state, WorkerState::Running);
    assert!(revision.follow_up_assignment.is_some());
    assert_eq!(executor.dispatches().len(), 2);
    assert!(
        executor.dispatches()[1]
            .2
            .contains("Include readiness status")
    );

    // Approval transitions worker cleanly to Idle (ready for next assignment).
    let approved = director
        .review(VibeReviewRequest {
            worker_id: worker_id.clone(),
            verdict: WorkerReviewVerdict::Approved,
            feedback: Some("Clean implementation".to_owned()),
            terminate_worker: false,
        })
        .await
        .unwrap();
    assert_eq!(approved.verdict, WorkerReviewVerdict::Approved);
    assert_eq!(approved.resulting_state, WorkerState::Idle);
    assert!(!approved.terminated);
}

#[tokio::test]
async fn vibe_assign_fails_when_nobody_would_do_the_work() {
    let mesh = Arc::new(InMemoryWorkerMesh::default());
    let director =
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap();
    let worker_id = WorkerSessionId::new("worker-idle").unwrap();
    let error = director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Fix the parser".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        AdvancedMiddlewareError::BackendFailed { .. }
    ));

    let status = director.status(Some(&worker_id)).await.unwrap();
    assert_eq!(status.workers[0].active_assignment, None);
    assert_ne!(status.workers[0].state, WorkerState::Running);
}

#[tokio::test]
async fn vibe_director_enforces_worker_limit_dead_worker_rejection_and_exit_teardown() {
    let mesh = Arc::new(RacingWorkerMesh::new());
    let config = VibeDirectorConfig {
        max_workers: 1,
        ..VibeDirectorConfig::default()
    };
    let director = VibeDirector::new(sample_identity(), mesh, config).unwrap();

    let first_id = WorkerSessionId::new("worker-one").unwrap();
    director
        .assign_task(VibeAssignRequest {
            worker_id: first_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Task one".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap();

    // Exceeding max_workers fails closed.
    let second_err = director
        .assign_task(VibeAssignRequest {
            worker_id: WorkerSessionId::new("worker-two").unwrap(),
            flavor: VibeCliFlavor::Fast,
            task: "Task two".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap_err();
    assert!(matches!(
        second_err,
        AdvancedMiddlewareError::WorkerLimitExceeded { max_workers: 1 }
    ));

    // Exiting Vibe mode terminates live workers and transitions back to Normal mode.
    let terminated = director.exit_vibe_mode().await.unwrap();
    assert_eq!(terminated, vec![first_id.clone()]);
    assert_eq!(director.mode().unwrap(), AgentMode::Normal);

    // Re-entering Vibe mode refuses dispatch to previously tombstoned worker.
    director.enter_vibe_mode().unwrap();
    let dead_err = director
        .assign_task(VibeAssignRequest {
            worker_id: first_id,
            flavor: VibeCliFlavor::Fast,
            task: "Revive dead worker".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap_err();
    assert!(matches!(
        dead_err,
        AdvancedMiddlewareError::InvalidWorkerState { .. }
    ));

    let events = director.lifecycle_events().unwrap();
    assert!(
        events
            .iter()
            .any(|evt| matches!(evt, VibeLifecycleEvent::Tombstone { .. }))
    );
}

#[tokio::test]
async fn vibe_tools_execute_assign_status_review_workflow_end_to_end() {
    let executor = Arc::new(RecordingWorkerExecutor::new());
    let mesh = Arc::new(InMemoryWorkerMesh::with_executor(executor));
    let director = Arc::new(
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap(),
    );
    let tools = create_vibe_tools(Arc::clone(&director));
    assert_eq!(tools.len(), 3);

    let assign_tool = &tools[0];
    let status_tool = &tools[1];
    let review_tool = &tools[2];

    let assign_out = assign_tool
        .execute(
            make_invocation(
                "vibe_assign",
                serde_json::json!({
                    "worker_id": "docs-worker",
                    "flavor": "fast",
                    "task": "Update README examples",
                    "allowed_paths": ["README.md"]
                }),
                vec![],
            ),
            tool_ctx(),
        )
        .await
        .unwrap();
    assert!(!assign_out.is_error);
    assert!(
        assign_out.details_json["spawned_new_worker"]
            .as_bool()
            .unwrap()
    );

    let status_out = status_tool
        .execute(
            make_invocation(
                "vibe_status",
                serde_json::json!({ "worker_id": "docs-worker" }),
                vec![],
            ),
            tool_ctx(),
        )
        .await
        .unwrap();
    assert_eq!(
        status_out.details_json["workers"][0]["state"].as_str(),
        Some("awaiting_review")
    );

    let review_out = review_tool
        .execute(
            make_invocation(
                "vibe_review",
                serde_json::json!({
                    "worker_id": "docs-worker",
                    "verdict": "approved",
                    "terminate_worker": true
                }),
                vec![],
            ),
            tool_ctx(),
        )
        .await
        .unwrap();
    assert_eq!(
        review_out.details_json["resulting_state"].as_str(),
        Some("dead")
    );
    assert!(review_out.details_json["terminated"].as_bool().unwrap());
}

#[tokio::test]
async fn vibe_slash_commands_parse_and_drive_director_lifecycle() {
    let executor = Arc::new(RecordingWorkerExecutor::new());
    let mesh = Arc::new(InMemoryWorkerMesh::with_executor(executor));
    let config = VibeDirectorConfig {
        initial_mode: AgentMode::Normal,
        ..VibeDirectorConfig::default()
    };
    let director = VibeDirector::new(sample_identity(), mesh, config).unwrap();

    assert_eq!(parse_vibe_command("/vibe").unwrap(), VibeCommand::Enter);
    let entered = director
        .execute_command(parse_vibe_command("/vibe on").unwrap())
        .await
        .unwrap();
    assert_eq!(entered.mode, AgentMode::Vibe);

    let assigned = director
        .execute_command(
            parse_vibe_command("/vibe assign --flavor good coder-1 Refactor storage index")
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(assigned.message.contains("coder-1"));

    let status = director
        .execute_command(parse_vibe_command("/vibe status").unwrap())
        .await
        .unwrap();
    assert_eq!(status.status.as_ref().unwrap().live_worker_count, 1);

    let reviewed = director
        .execute_command(parse_vibe_command("/vibe review coder-1 approve Looks solid").unwrap())
        .await
        .unwrap();
    assert!(reviewed.message.contains("approved"));

    let exited = director
        .execute_command(parse_vibe_command("/vibe off").unwrap())
        .await
        .unwrap();
    assert_eq!(exited.mode, AgentMode::Normal);
    assert!(parse_vibe_command("/vibe invalid-sub").is_err());
}

#[tokio::test]
async fn vibe_director_contributes_read_only_system_prompt_only_in_vibe_mode() {
    let mesh = Arc::new(InMemoryWorkerMesh::default());
    let director =
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap();

    let in_vibe = director
        .contribute_prompt(
            SessionId::initial(),
            BranchId::initial(),
            &ExecutionContextScope::UserGlobal,
        )
        .await
        .unwrap();
    assert_eq!(in_vibe.len(), 1);

    director.set_mode(AgentMode::Normal).unwrap();
    let in_normal = director
        .contribute_prompt(
            SessionId::initial(),
            BranchId::initial(),
            &ExecutionContextScope::UserGlobal,
        )
        .await
        .unwrap();
    assert_eq!(in_normal.len(), 0);
}

#[test]
fn vibe_slash_command_rejects_missing_boundaries_for_prefix_and_flavor_flag() {
    for malformed in [
        "/vibestatus",
        "/vibeoff",
        "/vibeon",
        "/vibeexit",
        "/vibe assign --flavorfast coder-1 Do work",
        "/vibe assign --flavorgood coder-1 Do work",
        "/vibe assign --flavor= coder-1 Do work",
        "/vibe assign --flavor",
    ] {
        assert!(
            matches!(
                parse_vibe_command(malformed),
                Err(AdvancedMiddlewareError::InvalidCommand(_))
            ),
            "expected InvalidCommand for `{malformed}`"
        );
    }

    assert_eq!(
        parse_vibe_command("/vibe assign --flavor=good coder-1 Refactor parser").unwrap(),
        VibeCommand::Assign {
            worker_id: WorkerSessionId::new("coder-1").unwrap(),
            flavor: VibeCliFlavor::Good,
            task: "Refactor parser".to_owned(),
        }
    );
    assert_eq!(
        parse_vibe_command("/vibe assign --flavor fast coder-1 Tidy imports").unwrap(),
        VibeCommand::Assign {
            worker_id: WorkerSessionId::new("coder-1").unwrap(),
            flavor: VibeCliFlavor::Fast,
            task: "Tidy imports".to_owned(),
        }
    );
}

#[tokio::test]
async fn vibe_review_changes_requested_failure_leaves_review_state_and_events_unmutated() {
    let executor = Arc::new(RecordingWorkerExecutor::new());
    let mesh = Arc::new(InMemoryWorkerMesh::with_executor(executor));
    let config = VibeDirectorConfig {
        max_task_bytes: 64,
        max_assignments_per_worker: 2,
        ..VibeDirectorConfig::default()
    };
    let director = VibeDirector::new(sample_identity(), mesh, config).unwrap();
    let worker_id = WorkerSessionId::new("worker-atomic").unwrap();

    director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Initial task".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap();
    let _ = director.status(Some(&worker_id)).await.unwrap();
    let events_before = director.lifecycle_events().unwrap();

    // 1. Feedback fits in max_task_bytes (50 <= 64), but prefixed task ("Review changes requested: " + 50 = 76 > 64) fails.
    let borderline_feedback = "x".repeat(50);
    let len_err = director
        .review(VibeReviewRequest {
            worker_id: worker_id.clone(),
            verdict: WorkerReviewVerdict::ChangesRequested,
            feedback: Some(borderline_feedback),
            terminate_worker: false,
        })
        .await
        .unwrap_err();
    assert!(matches!(
        len_err,
        AdvancedMiddlewareError::LimitExceeded { .. }
    ));
    assert_eq!(
        director.status(Some(&worker_id)).await.unwrap().workers[0].last_review,
        None
    );
    assert_eq!(director.lifecycle_events().unwrap(), events_before);

    // 2. Reviewing with ChangesRequested outside Vibe mode fails without mutating review state.
    director.set_mode(AgentMode::Normal).unwrap();
    let mode_err = director
        .review(VibeReviewRequest {
            worker_id: worker_id.clone(),
            verdict: WorkerReviewVerdict::ChangesRequested,
            feedback: Some("Short fix".to_owned()),
            terminate_worker: false,
        })
        .await
        .unwrap_err();
    assert!(matches!(
        mode_err,
        AdvancedMiddlewareError::InvalidConstraint(_)
    ));
    assert_eq!(
        director.status(Some(&worker_id)).await.unwrap().workers[0].last_review,
        None
    );
    assert_eq!(director.lifecycle_events().unwrap(), events_before);

    // 3. Exhausting max_assignments_per_worker causes ChangesRequested to fail cleanly without mutating last_review.
    director.enter_vibe_mode().unwrap();
    director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Second task".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap();
    let _ = director.status(Some(&worker_id)).await.unwrap();
    let events_at_cap = director.lifecycle_events().unwrap();

    let cap_err = director
        .review(VibeReviewRequest {
            worker_id: worker_id.clone(),
            verdict: WorkerReviewVerdict::ChangesRequested,
            feedback: Some("Third turn blocked".to_owned()),
            terminate_worker: false,
        })
        .await
        .unwrap_err();
    assert!(matches!(
        cap_err,
        AdvancedMiddlewareError::LimitExceeded { .. }
    ));
    assert_eq!(
        director.status(Some(&worker_id)).await.unwrap().workers[0].last_review,
        None
    );
    assert_eq!(director.lifecycle_events().unwrap(), events_at_cap);
}

struct FailingSpawnMesh;

#[async_trait]
impl VibeWorkerMesh for FailingSpawnMesh {
    async fn spawn_worker(
        &self,
        _spec: VibeWorkerSpawnSpec,
    ) -> Result<WorkerRuntimeInfo, AdvancedMiddlewareError> {
        Err(AdvancedMiddlewareError::backend_failed(
            "vibe",
            "simulated spawn failure",
        ))
    }

    async fn dispatch(
        &self,
        worker_id: &WorkerSessionId,
        _dispatch: VibeWorkerDispatch,
    ) -> Result<VibeDispatchAck, AdvancedMiddlewareError> {
        Err(AdvancedMiddlewareError::WorkerNotFound {
            worker_id: worker_id.as_str().to_owned(),
        })
    }

    async fn poll_result(
        &self,
        worker_id: &WorkerSessionId,
    ) -> Result<Option<VibeWorkerTurnResult>, AdvancedMiddlewareError> {
        Err(AdvancedMiddlewareError::WorkerNotFound {
            worker_id: worker_id.as_str().to_owned(),
        })
    }

    async fn terminate_worker(
        &self,
        worker_id: &WorkerSessionId,
        _reason: &str,
    ) -> Result<bool, AdvancedMiddlewareError> {
        Err(AdvancedMiddlewareError::WorkerNotFound {
            worker_id: worker_id.as_str().to_owned(),
        })
    }
}

#[tokio::test]
async fn vibe_approve_running_worker_clears_active_assignment_and_kill_dead_is_idempotent() {
    // 1. Approving a still-Running worker clears active_assignment alongside state = Idle.
    let mesh = Arc::new(RacingWorkerMesh::new());
    let director =
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap();
    let worker_id = WorkerSessionId::new("worker-inflight").unwrap();

    director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Long-running task".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap();

    let running_snap = director.status(Some(&worker_id)).await.unwrap();
    assert_eq!(running_snap.workers[0].state, WorkerState::Running);
    assert!(running_snap.workers[0].active_assignment.is_some());

    let approved = director
        .review(VibeReviewRequest {
            worker_id: worker_id.clone(),
            verdict: WorkerReviewVerdict::Approved,
            feedback: None,
            terminate_worker: false,
        })
        .await
        .unwrap();
    assert_eq!(approved.resulting_state, WorkerState::Idle);
    let idle_snap = director.status(Some(&worker_id)).await.unwrap();
    assert_eq!(idle_snap.workers[0].state, WorkerState::Idle);
    assert_eq!(idle_snap.workers[0].active_assignment, None);

    // 2. Killing an already-Dead worker is idempotent and emits no duplicate Tombstone.
    let first_kill = director
        .kill_worker(&worker_id, "explicit-kill")
        .await
        .unwrap();
    assert_eq!(first_kill.worker_id, worker_id);
    let second_kill = director
        .kill_worker(&worker_id, "explicit-kill")
        .await
        .unwrap();
    assert!(!second_kill.cancelled_in_flight);

    let tombstones = director
        .lifecycle_events()
        .unwrap()
        .into_iter()
        .filter(|evt| matches!(evt, VibeLifecycleEvent::Tombstone { .. }))
        .count();
    assert_eq!(tombstones, 1);

    // 3. Killing or querying a SpawnFailed tombstone does not fail with WorkerNotFound or duplicate tombstones.
    let failing_director = VibeDirector::new(
        sample_identity(),
        Arc::new(FailingSpawnMesh),
        VibeDirectorConfig::default(),
    )
    .unwrap();
    let failed_id = WorkerSessionId::new("worker-spawn-fail").unwrap();
    assert!(
        failing_director
            .assign_task(VibeAssignRequest {
                worker_id: failed_id.clone(),
                flavor: VibeCliFlavor::Fast,
                task: "Will fail to spawn".to_owned(),
                model_hint: None,
                allowed_paths: Vec::new(),
            })
            .await
            .is_err()
    );

    let status_report = failing_director.status(Some(&failed_id)).await.unwrap();
    assert_eq!(status_report.workers[0].state, WorkerState::Dead);

    let kill_failed = failing_director
        .kill_worker(&failed_id, "cleanup")
        .await
        .unwrap();
    assert!(!kill_failed.cancelled_in_flight);

    let spawn_fail_tombstones: Vec<_> = failing_director
        .lifecycle_events()
        .unwrap()
        .into_iter()
        .filter(|evt| {
            matches!(
                evt,
                VibeLifecycleEvent::Tombstone {
                    reason: VibeTombstoneReason::SpawnFailed,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(spawn_fail_tombstones.len(), 1);
    let all_tombstones = failing_director
        .lifecycle_events()
        .unwrap()
        .into_iter()
        .filter(|evt| matches!(evt, VibeLifecycleEvent::Tombstone { .. }))
        .count();
    assert_eq!(all_tombstones, 1);
}

#[tokio::test]
async fn vibe_director_enforces_bounds_on_allowed_paths_and_model_hint() {
    let mesh = Arc::new(RacingWorkerMesh::new());
    let director = Arc::new(
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap(),
    );
    let worker_id = WorkerSessionId::new("worker-bounds").unwrap();

    // Exceeding MAX_VIBE_ALLOWED_PATHS fails closed without spawning a worker.
    let too_many_paths: Vec<String> = (0..=MAX_VIBE_ALLOWED_PATHS)
        .map(|idx| format!("src/file_{idx}.rs"))
        .collect();
    let count_err = director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Scoped edit".to_owned(),
            model_hint: None,
            allowed_paths: too_many_paths,
        })
        .await
        .unwrap_err();
    assert!(matches!(
        count_err,
        AdvancedMiddlewareError::LimitExceeded {
            resource: "vibe_allowed_paths",
            max: MAX_VIBE_ALLOWED_PATHS,
            ..
        }
    ));

    // Oversized single allowed_paths element fails closed without spawning a worker.
    let oversized_path = "a".repeat(MAX_VIBE_ALLOWED_PATH_BYTES + 1);
    let path_len_err = director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Scoped edit".to_owned(),
            model_hint: None,
            allowed_paths: vec![oversized_path],
        })
        .await
        .unwrap_err();
    assert!(matches!(
        path_len_err,
        AdvancedMiddlewareError::LimitExceeded {
            resource: "vibe_allowed_path_bytes",
            max: MAX_VIBE_ALLOWED_PATH_BYTES,
            ..
        }
    ));

    // Oversized model_hint fails closed without spawning a worker.
    let oversized_model = "m".repeat(MAX_VIBE_MODEL_HINT_BYTES + 1);
    let hint_err = director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Scoped edit".to_owned(),
            model_hint: Some(oversized_model),
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap_err();
    assert!(matches!(
        hint_err,
        AdvancedMiddlewareError::LimitExceeded {
            resource: "vibe_model_hint_bytes",
            max: MAX_VIBE_MODEL_HINT_BYTES,
            ..
        }
    ));

    // Parent traversal or absolute allowed_paths and control characters in model_hint fail closed.
    for bad_path in ["../escape.rs", "/abs/path.rs", "   "] {
        let err = director
            .assign_task(VibeAssignRequest {
                worker_id: worker_id.clone(),
                flavor: VibeCliFlavor::Fast,
                task: "Scoped edit".to_owned(),
                model_hint: None,
                allowed_paths: vec![bad_path.to_owned()],
            })
            .await
            .unwrap_err();
        assert!(matches!(err, AdvancedMiddlewareError::InvalidConstraint(_)));
    }
    let ctrl_hint_err = director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Scoped edit".to_owned(),
            model_hint: Some("model\nnewline".to_owned()),
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap_err();
    assert!(matches!(
        ctrl_hint_err,
        AdvancedMiddlewareError::InvalidConstraint(_)
    ));

    // No worker was spawned across any of the rejected attempts.
    let before_valid = director.status(None).await.unwrap();
    assert_eq!(before_valid.live_worker_count, 0);
    assert_eq!(before_valid.dead_worker_count, 0);

    // Exact upper bounds are accepted cleanly.
    let exact_paths: Vec<String> = (0..MAX_VIBE_ALLOWED_PATHS)
        .map(|idx| format!("src/mod_{idx}.rs"))
        .collect();
    let exact_hint = "m".repeat(MAX_VIBE_MODEL_HINT_BYTES);
    let outcome = director
        .assign_task(VibeAssignRequest {
            worker_id,
            flavor: VibeCliFlavor::Good,
            task: "Bounded assignment".to_owned(),
            model_hint: Some(exact_hint),
            allowed_paths: exact_paths,
        })
        .await
        .unwrap();
    assert!(outcome.spawned_new_worker);
}

#[tokio::test]
async fn vibe_tool_deserialization_errors_redact_sensitive_argument_values() {
    let mesh = Arc::new(InMemoryWorkerMesh::default());
    let director = Arc::new(
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap(),
    );
    let tools = create_vibe_tools(director);
    let assign_tool = &tools[0];
    let status_tool = &tools[1];
    let review_tool = &tools[2];

    let assign_err = assign_tool
        .execute(
            make_invocation(
                "vibe_assign",
                serde_json::json!({
                    "worker_id": "worker-redact",
                    "task": "Fix bug",
                    "flavor": "Authorization: Bearer vibe-assign-secret"
                }),
                vec![],
            ),
            tool_ctx(),
        )
        .await
        .unwrap_err();
    let SdkError::InvalidArgument(assign_msg) = assign_err else {
        panic!("expected InvalidArgument, got {assign_err:?}");
    };
    assert!(!assign_msg.contains("vibe-assign-secret"));
    assert!(assign_msg.contains(REDACTED_PLACEHOLDER));

    let status_err = status_tool
        .execute(
            make_invocation(
                "vibe_status",
                serde_json::json!("Authorization: Bearer vibe-status-secret"),
                vec![],
            ),
            tool_ctx(),
        )
        .await
        .unwrap_err();
    let SdkError::InvalidArgument(status_msg) = status_err else {
        panic!("expected InvalidArgument, got {status_err:?}");
    };
    assert!(!status_msg.contains("vibe-status-secret"));
    assert!(status_msg.contains(REDACTED_PLACEHOLDER));

    // Also verify `VibeAssignTool` maps oversized `model_hint` / `allowed_paths` cleanly.
    let assign_limit_err = assign_tool
        .execute(
            make_invocation(
                "vibe_assign",
                serde_json::json!({
                    "worker_id": "worker-redact",
                    "task": "Scoped edit",
                    "model_hint": "m".repeat(MAX_VIBE_MODEL_HINT_BYTES + 1)
                }),
                vec![],
            ),
            tool_ctx(),
        )
        .await
        .unwrap_err();
    assert!(matches!(assign_limit_err, SdkError::InvalidArgument(_)));

    let review_err = review_tool
        .execute(
            make_invocation(
                "vibe_review",
                serde_json::json!({
                    "worker_id": "worker-redact",
                    "verdict": "api_key=vibe-review-secret"
                }),
                vec![],
            ),
            tool_ctx(),
        )
        .await
        .unwrap_err();
    let SdkError::InvalidArgument(review_msg) = review_err else {
        panic!("expected InvalidArgument, got {review_err:?}");
    };
    assert!(!review_msg.contains("vibe-review-secret"));
    assert!(review_msg.contains(REDACTED_PLACEHOLDER));
}

#[tokio::test]
async fn vibe_director_rejects_windows_drive_prefixes_ads_colons_and_bidi_controls_in_allowed_paths()
 {
    let mesh = Arc::new(RacingWorkerMesh::new());
    let director = Arc::new(
        VibeDirector::new(sample_identity(), mesh, VibeDirectorConfig::default()).unwrap(),
    );
    let worker_id = WorkerSessionId::new("worker-path-confinement").unwrap();

    let forbidden_paths = [
        r"C:\Windows\System32",
        "C:/Users/victim",
        "C:secret.txt",
        "c:relative/file.rs",
        r"D:\repo\secret.rs",
        "src/lib.rs:hidden",
        "src/lib.rs:$DATA",
        ":stream",
        r"\Windows\System32",
        r"\\server\share\file.rs",
        r"src\..\escape.rs",
        "src/\u{202E}txt.rs",
        "src/\u{2066}spoof\u{2069}/lib.rs",
        "src/\u{200F}file.rs",
        "src/\u{061C}file.rs",
    ];

    for bad_path in forbidden_paths {
        let err = director
            .assign_task(VibeAssignRequest {
                worker_id: worker_id.clone(),
                flavor: VibeCliFlavor::Fast,
                task: "Scoped edit".to_owned(),
                model_hint: None,
                allowed_paths: vec![bad_path.to_owned()],
            })
            .await
            .unwrap_err();
        assert!(
            matches!(err, AdvancedMiddlewareError::InvalidConstraint(_)),
            "expected InvalidConstraint for allowed_paths entry `{bad_path:?}`, got `{err:?}`"
        );
    }

    let bidi_hint_err = director
        .assign_task(VibeAssignRequest {
            worker_id: worker_id.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Scoped edit".to_owned(),
            model_hint: Some("model-\u{202E}fast".to_owned()),
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap_err();
    assert!(matches!(
        bidi_hint_err,
        AdvancedMiddlewareError::InvalidConstraint(_)
    ));

    // None of the rejected requests spawned a worker.
    let status_before = director.status(None).await.unwrap();
    assert_eq!(status_before.live_worker_count, 0);
    assert_eq!(status_before.dead_worker_count, 0);

    // Safe relative paths without drive prefixes, colons, traversal, or bidi controls succeed.
    let outcome = director
        .assign_task(VibeAssignRequest {
            worker_id,
            flavor: VibeCliFlavor::Fast,
            task: "Valid relative edit".to_owned(),
            model_hint: Some("vibe-fast".to_owned()),
            allowed_paths: vec![
                "src/lib.rs".to_owned(),
                "tests/vibe_behavior.rs".to_owned(),
                r"src\nested\file.rs".to_owned(),
            ],
        })
        .await
        .unwrap();
    assert!(outcome.spawned_new_worker);
}

#[derive(Default)]
struct Gate {
    entered: Notify,
    release: Notify,
}

struct RacingWorkerMesh {
    spawn_gate: Mutex<Option<Arc<Gate>>>,
    dispatch_gate: Mutex<Option<Arc<Gate>>>,
    poll_gate: Mutex<Option<Arc<Gate>>>,
    next_poll_result: Mutex<Option<VibeWorkerTurnResult>>,
    dispatch_calls: AtomicUsize,
}

impl RacingWorkerMesh {
    fn new() -> Self {
        Self {
            spawn_gate: Mutex::new(None),
            dispatch_gate: Mutex::new(None),
            poll_gate: Mutex::new(None),
            next_poll_result: Mutex::new(None),
            dispatch_calls: AtomicUsize::new(0),
        }
    }

    fn arm_spawn_gate(&self) -> Arc<Gate> {
        let gate = Arc::new(Gate::default());
        *self.spawn_gate.lock().unwrap() = Some(Arc::clone(&gate));
        gate
    }

    fn arm_dispatch_gate(&self) -> Arc<Gate> {
        let gate = Arc::new(Gate::default());
        *self.dispatch_gate.lock().unwrap() = Some(Arc::clone(&gate));
        gate
    }

    fn arm_poll_gate(&self, result: VibeWorkerTurnResult) -> Arc<Gate> {
        let gate = Arc::new(Gate::default());
        *self.next_poll_result.lock().unwrap() = Some(result);
        *self.poll_gate.lock().unwrap() = Some(Arc::clone(&gate));
        gate
    }
}

#[async_trait]
impl VibeWorkerMesh for RacingWorkerMesh {
    async fn spawn_worker(
        &self,
        spec: VibeWorkerSpawnSpec,
    ) -> Result<WorkerRuntimeInfo, AdvancedMiddlewareError> {
        let gate = self.spawn_gate.lock().unwrap().take();
        if let Some(active) = gate {
            active.entered.notify_one();
            active.release.notified().await;
        }
        Ok(WorkerRuntimeInfo {
            model_resolved: Some("vibe-fast".to_owned()),
            persistent_session_ref: Some(format!("agent://racing/{}", spec.worker_id)),
            worker_id: spec.worker_id,
        })
    }

    async fn dispatch(
        &self,
        worker_id: &WorkerSessionId,
        dispatch: VibeWorkerDispatch,
    ) -> Result<VibeDispatchAck, AdvancedMiddlewareError> {
        self.dispatch_calls.fetch_add(1, Ordering::SeqCst);
        let gate = self.dispatch_gate.lock().unwrap().take();
        if let Some(active) = gate {
            active.entered.notify_one();
            active.release.notified().await;
        }
        let (assignment_id, mode) = match dispatch {
            VibeWorkerDispatch::StartTurn { assignment_id, .. } => {
                (assignment_id, VibeDispatchMode::StartedTurn)
            }
            VibeWorkerDispatch::SteerTurn { assignment_id, .. } => {
                (assignment_id, VibeDispatchMode::SteeredRunningTurn)
            }
        };
        Ok(VibeDispatchAck {
            worker_id: worker_id.clone(),
            assignment_id,
            mode,
        })
    }

    async fn poll_result(
        &self,
        _worker_id: &WorkerSessionId,
    ) -> Result<Option<VibeWorkerTurnResult>, AdvancedMiddlewareError> {
        let gate = self.poll_gate.lock().unwrap().take();
        if let Some(active) = gate {
            active.entered.notify_one();
            active.release.notified().await;
        }
        Ok(self.next_poll_result.lock().unwrap().take())
    }

    async fn terminate_worker(
        &self,
        _worker_id: &WorkerSessionId,
        _reason: &str,
    ) -> Result<bool, AdvancedMiddlewareError> {
        Ok(true)
    }
}

#[tokio::test]
async fn vibe_director_never_resurrects_tombstoned_workers_across_async_races() {
    // 1. Concurrent `kill_worker` during `assign_task` dispatch().await must not resurrect `Dead` -> `Running`.
    let dispatch_mesh = Arc::new(RacingWorkerMesh::new());
    let dispatch_director = Arc::new(
        VibeDirector::new(
            sample_identity(),
            Arc::clone(&dispatch_mesh) as _,
            VibeDirectorConfig::default(),
        )
        .unwrap(),
    );
    let worker_dispatch = WorkerSessionId::new("worker-race-dispatch").unwrap();
    let dispatch_gate = dispatch_mesh.arm_dispatch_gate();

    let assign_director = Arc::clone(&dispatch_director);
    let assign_worker = worker_dispatch.clone();
    let assign_handle = tokio::spawn(async move {
        assign_director
            .assign_task(VibeAssignRequest {
                worker_id: assign_worker,
                flavor: VibeCliFlavor::Fast,
                task: "Initial work".to_owned(),
                model_hint: None,
                allowed_paths: Vec::new(),
            })
            .await
    });

    dispatch_gate.entered.notified().await;
    dispatch_director
        .kill_worker(&worker_dispatch, "explicit-kill")
        .await
        .unwrap();
    dispatch_gate.release.notify_one();

    let assign_err = assign_handle.await.unwrap().unwrap_err();
    assert!(matches!(
        assign_err,
        AdvancedMiddlewareError::InvalidWorkerState {
            ref state,
            ref action,
            ..
        } if state == "dead" && action == "assign"
    ));
    let dispatch_report = dispatch_director
        .status(Some(&worker_dispatch))
        .await
        .unwrap();
    assert_eq!(dispatch_report.live_worker_count, 0);
    assert_eq!(dispatch_report.dead_worker_count, 1);
    assert_eq!(dispatch_report.workers[0].state, WorkerState::Dead);
    assert_eq!(dispatch_report.workers[0].active_assignment, None);
    assert_eq!(dispatch_report.workers[0].turns_dispatched, 0);
    assert!(
        !dispatch_director
            .lifecycle_events()
            .unwrap()
            .iter()
            .any(|evt| matches!(evt, VibeLifecycleEvent::TurnStarted { .. }))
    );

    // 2. Concurrent `kill_worker` during `assign_task` spawn_worker().await aborts before dispatch.
    let spawn_mesh = Arc::new(RacingWorkerMesh::new());
    let spawn_director = Arc::new(
        VibeDirector::new(
            sample_identity(),
            Arc::clone(&spawn_mesh) as _,
            VibeDirectorConfig::default(),
        )
        .unwrap(),
    );
    let worker_spawn = WorkerSessionId::new("worker-race-spawn").unwrap();
    let spawn_gate = spawn_mesh.arm_spawn_gate();

    let spawn_dir_clone = Arc::clone(&spawn_director);
    let spawn_worker_clone = worker_spawn.clone();
    let spawn_handle = tokio::spawn(async move {
        spawn_dir_clone
            .assign_task(VibeAssignRequest {
                worker_id: spawn_worker_clone,
                flavor: VibeCliFlavor::Fast,
                task: "Spawn race".to_owned(),
                model_hint: None,
                allowed_paths: Vec::new(),
            })
            .await
    });

    spawn_gate.entered.notified().await;
    spawn_director
        .kill_worker(&worker_spawn, "explicit-kill")
        .await
        .unwrap();
    spawn_gate.release.notify_one();

    let spawn_err = spawn_handle.await.unwrap().unwrap_err();
    assert!(matches!(
        spawn_err,
        AdvancedMiddlewareError::InvalidWorkerState {
            ref state,
            ref action,
            ..
        } if state == "dead" && action == "assign"
    ));
    assert_eq!(spawn_mesh.dispatch_calls.load(Ordering::SeqCst), 0);
    let spawn_report = spawn_director.status(Some(&worker_spawn)).await.unwrap();
    assert_eq!(spawn_report.workers[0].state, WorkerState::Dead);
    assert_eq!(spawn_report.live_worker_count, 0);

    // 3. Concurrent `kill_worker` during `status` poll_result().await must not resurrect `Dead`
    //    to `AwaitingReview` (Completed) or `Idle` (Failed).
    for (idx, settled_status) in [VibeTurnStatus::Completed, VibeTurnStatus::Failed]
        .into_iter()
        .enumerate()
    {
        let status_mesh = Arc::new(RacingWorkerMesh::new());
        let status_director = Arc::new(
            VibeDirector::new(
                sample_identity(),
                Arc::clone(&status_mesh) as _,
                VibeDirectorConfig::default(),
            )
            .unwrap(),
        );
        let worker_status = WorkerSessionId::new(format!("worker-race-status-{idx}")).unwrap();
        let assigned = status_director
            .assign_task(VibeAssignRequest {
                worker_id: worker_status.clone(),
                flavor: VibeCliFlavor::Fast,
                task: "Active turn".to_owned(),
                model_hint: None,
                allowed_paths: Vec::new(),
            })
            .await
            .unwrap();

        let poll_gate = status_mesh.arm_poll_gate(VibeWorkerTurnResult {
            assignment_id: assigned.assignment_id,
            status: settled_status,
            summary: "Settled concurrently with kill".to_owned(),
            modified_files: vec!["src/lib.rs".to_owned()],
            diff_digest: None,
            tool_calls_executed: 1,
        });

        let status_dir_clone = Arc::clone(&status_director);
        let status_worker_clone = worker_status.clone();
        let status_handle =
            tokio::spawn(async move { status_dir_clone.status(Some(&status_worker_clone)).await });

        poll_gate.entered.notified().await;
        status_director
            .kill_worker(&worker_status, "explicit-kill")
            .await
            .unwrap();
        poll_gate.release.notify_one();

        let report = status_handle.await.unwrap().unwrap();
        assert_eq!(report.live_worker_count, 0);
        assert_eq!(report.dead_worker_count, 1);
        assert_eq!(report.workers[0].state, WorkerState::Dead);
        assert_eq!(report.workers[0].last_result, None);
        assert!(
            !status_director
                .lifecycle_events()
                .unwrap()
                .iter()
                .any(|evt| matches!(evt, VibeLifecycleEvent::TurnSettled { .. }))
        );
    }

    // 4. Concurrent `exit_vibe_mode` during `review` (Approved and ChangesRequested) must not
    //    resurrect `Dead` back to `Idle` or `Running`.
    let review_mesh = Arc::new(RacingWorkerMesh::new());
    let review_director = Arc::new(
        VibeDirector::new(
            sample_identity(),
            Arc::clone(&review_mesh) as _,
            VibeDirectorConfig::default(),
        )
        .unwrap(),
    );
    let worker_review = WorkerSessionId::new("worker-race-review").unwrap();
    let assigned_review = review_director
        .assign_task(VibeAssignRequest {
            worker_id: worker_review.clone(),
            flavor: VibeCliFlavor::Good,
            task: "Implement feature".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap();

    let review_poll_gate = review_mesh.arm_poll_gate(VibeWorkerTurnResult {
        assignment_id: assigned_review.assignment_id,
        status: VibeTurnStatus::Completed,
        summary: "Finished before exit".to_owned(),
        modified_files: Vec::new(),
        diff_digest: None,
        tool_calls_executed: 2,
    });

    let review_dir_clone = Arc::clone(&review_director);
    let review_worker_clone = worker_review.clone();
    let review_handle = tokio::spawn(async move {
        review_dir_clone
            .review(VibeReviewRequest {
                worker_id: review_worker_clone,
                verdict: WorkerReviewVerdict::Approved,
                feedback: None,
                terminate_worker: false,
            })
            .await
    });

    review_poll_gate.entered.notified().await;
    let exited = review_director.exit_vibe_mode().await.unwrap();
    assert_eq!(exited, vec![worker_review.clone()]);
    review_poll_gate.release.notify_one();

    let review_err = review_handle.await.unwrap().unwrap_err();
    assert!(matches!(
        review_err,
        AdvancedMiddlewareError::InvalidWorkerState {
            ref state,
            ref action,
            ..
        } if state == "dead" && action == "review"
    ));
    let review_report = review_director.status(Some(&worker_review)).await.unwrap();
    assert_eq!(review_report.mode, AgentMode::Normal);
    assert_eq!(review_report.live_worker_count, 0);
    assert_eq!(review_report.dead_worker_count, 1);
    assert_eq!(review_report.workers[0].state, WorkerState::Dead);
    assert_eq!(review_report.workers[0].last_review, None);
    assert!(
        !review_director
            .lifecycle_events()
            .unwrap()
            .iter()
            .any(|evt| matches!(evt, VibeLifecycleEvent::ReviewRecorded { .. }))
    );

    // 5. Concurrent `kill_worker` during `review(ChangesRequested)` follow-up dispatch must not
    //    resurrect the tombstone or record a review.
    let changes_mesh = Arc::new(RacingWorkerMesh::new());
    let changes_director = Arc::new(
        VibeDirector::new(
            sample_identity(),
            Arc::clone(&changes_mesh) as _,
            VibeDirectorConfig::default(),
        )
        .unwrap(),
    );
    let worker_changes = WorkerSessionId::new("worker-race-changes").unwrap();
    changes_director
        .assign_task(VibeAssignRequest {
            worker_id: worker_changes.clone(),
            flavor: VibeCliFlavor::Good,
            task: "First pass".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap();

    let followup_gate = changes_mesh.arm_dispatch_gate();
    let changes_dir_clone = Arc::clone(&changes_director);
    let changes_worker_clone = worker_changes.clone();
    let changes_handle = tokio::spawn(async move {
        changes_dir_clone
            .review(VibeReviewRequest {
                worker_id: changes_worker_clone,
                verdict: WorkerReviewVerdict::ChangesRequested,
                feedback: Some("Add regression test".to_owned()),
                terminate_worker: false,
            })
            .await
    });

    followup_gate.entered.notified().await;
    changes_director
        .kill_worker(&worker_changes, "explicit-kill")
        .await
        .unwrap();
    followup_gate.release.notify_one();

    let changes_err = changes_handle.await.unwrap().unwrap_err();
    assert!(matches!(
        changes_err,
        AdvancedMiddlewareError::InvalidWorkerState {
            ref state,
            ..
        } if state == "dead"
    ));
    let changes_report = changes_director
        .status(Some(&worker_changes))
        .await
        .unwrap();
    assert_eq!(changes_report.workers[0].state, WorkerState::Dead);
    assert_eq!(changes_report.workers[0].last_review, None);
    assert!(
        !changes_director
            .lifecycle_events()
            .unwrap()
            .iter()
            .any(|evt| matches!(evt, VibeLifecycleEvent::ReviewRecorded { .. }))
    );
}

struct TrackingRaceMesh {
    spawn_gate: Mutex<Option<Arc<Gate>>>,
    dispatch_gate: Mutex<Option<Arc<Gate>>>,
    terminate_gate: Mutex<Option<Arc<Gate>>>,
    live_workers: Mutex<std::collections::BTreeSet<WorkerSessionId>>,
    dispatch_calls: AtomicUsize,
}

impl TrackingRaceMesh {
    fn new() -> Self {
        Self {
            spawn_gate: Mutex::new(None),
            dispatch_gate: Mutex::new(None),
            terminate_gate: Mutex::new(None),
            live_workers: Mutex::new(std::collections::BTreeSet::new()),
            dispatch_calls: AtomicUsize::new(0),
        }
    }

    fn arm_spawn_gate(&self) -> Arc<Gate> {
        let gate = Arc::new(Gate::default());
        *self.spawn_gate.lock().unwrap() = Some(Arc::clone(&gate));
        gate
    }

    fn arm_dispatch_gate(&self) -> Arc<Gate> {
        let gate = Arc::new(Gate::default());
        *self.dispatch_gate.lock().unwrap() = Some(Arc::clone(&gate));
        gate
    }

    fn arm_terminate_gate(&self) -> Arc<Gate> {
        let gate = Arc::new(Gate::default());
        *self.terminate_gate.lock().unwrap() = Some(Arc::clone(&gate));
        gate
    }

    fn live_worker_ids(&self) -> Vec<WorkerSessionId> {
        self.live_workers.lock().unwrap().iter().cloned().collect()
    }
}

#[async_trait]
impl VibeWorkerMesh for TrackingRaceMesh {
    async fn spawn_worker(
        &self,
        spec: VibeWorkerSpawnSpec,
    ) -> Result<WorkerRuntimeInfo, AdvancedMiddlewareError> {
        let gate = self.spawn_gate.lock().unwrap().take();
        if let Some(active) = gate {
            active.entered.notify_one();
            active.release.notified().await;
        }
        self.live_workers
            .lock()
            .unwrap()
            .insert(spec.worker_id.clone());
        Ok(WorkerRuntimeInfo {
            model_resolved: Some("vibe-fast".to_owned()),
            persistent_session_ref: Some(format!("agent://tracking/{}", spec.worker_id)),
            worker_id: spec.worker_id,
        })
    }

    async fn dispatch(
        &self,
        worker_id: &WorkerSessionId,
        dispatch: VibeWorkerDispatch,
    ) -> Result<VibeDispatchAck, AdvancedMiddlewareError> {
        self.dispatch_calls.fetch_add(1, Ordering::SeqCst);
        let gate = self.dispatch_gate.lock().unwrap().take();
        if let Some(active) = gate {
            active.entered.notify_one();
            active.release.notified().await;
        }
        let (assignment_id, mode) = match dispatch {
            VibeWorkerDispatch::StartTurn { assignment_id, .. } => {
                (assignment_id, VibeDispatchMode::StartedTurn)
            }
            VibeWorkerDispatch::SteerTurn { assignment_id, .. } => {
                (assignment_id, VibeDispatchMode::SteeredRunningTurn)
            }
        };
        Ok(VibeDispatchAck {
            worker_id: worker_id.clone(),
            assignment_id,
            mode,
        })
    }

    async fn poll_result(
        &self,
        _worker_id: &WorkerSessionId,
    ) -> Result<Option<VibeWorkerTurnResult>, AdvancedMiddlewareError> {
        Ok(None)
    }

    async fn terminate_worker(
        &self,
        worker_id: &WorkerSessionId,
        _reason: &str,
    ) -> Result<bool, AdvancedMiddlewareError> {
        let gate = self.terminate_gate.lock().unwrap().take();
        if let Some(active) = gate {
            active.entered.notify_one();
            active.release.notified().await;
        }
        let existed = self.live_workers.lock().unwrap().remove(worker_id);
        Ok(existed)
    }
}

#[tokio::test]
async fn vibe_director_enforces_concurrent_assignment_caps_starting_guards_and_leak_free_teardown()
{
    // 1. Concurrent `assign_task` calls must not bypass `max_assignments_per_worker`.
    let cap_mesh = Arc::new(TrackingRaceMesh::new());
    let cap_director = Arc::new(
        VibeDirector::new(
            sample_identity(),
            Arc::clone(&cap_mesh) as _,
            VibeDirectorConfig {
                max_assignments_per_worker: 2,
                ..VibeDirectorConfig::default()
            },
        )
        .unwrap(),
    );
    let worker_cap = WorkerSessionId::new("worker-cap").unwrap();
    cap_director
        .assign_task(VibeAssignRequest {
            worker_id: worker_cap.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Turn 1".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap();

    let dispatch_gate = cap_mesh.arm_dispatch_gate();
    let dir_first = Arc::clone(&cap_director);
    let w_first = worker_cap.clone();
    let first_task = tokio::spawn(async move {
        dir_first
            .assign_task(VibeAssignRequest {
                worker_id: w_first,
                flavor: VibeCliFlavor::Fast,
                task: "Turn 2".to_owned(),
                model_hint: None,
                allowed_paths: Vec::new(),
            })
            .await
    });
    dispatch_gate.entered.notified().await;

    let second_err = cap_director
        .assign_task(VibeAssignRequest {
            worker_id: worker_cap.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Turn 3 must fail cap".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap_err();
    assert!(matches!(
        second_err,
        AdvancedMiddlewareError::LimitExceeded {
            resource: "vibe_assignments_per_worker",
            ..
        }
    ));

    dispatch_gate.release.notify_one();
    let second_ok = first_task.await.unwrap().unwrap();
    assert_eq!(second_ok.turn_number, 2);
    assert_eq!(cap_mesh.dispatch_calls.load(Ordering::SeqCst), 2);

    // 2. Concurrent `assign_task` while worker is `Starting` must fail closed without dispatching.
    let start_mesh = Arc::new(TrackingRaceMesh::new());
    let start_director = Arc::new(
        VibeDirector::new(
            sample_identity(),
            Arc::clone(&start_mesh) as _,
            VibeDirectorConfig::default(),
        )
        .unwrap(),
    );
    let worker_starting = WorkerSessionId::new("worker-starting").unwrap();
    let spawn_gate = start_mesh.arm_spawn_gate();
    let dir_spawn = Arc::clone(&start_director);
    let w_spawn = worker_starting.clone();
    let spawn_task = tokio::spawn(async move {
        dir_spawn
            .assign_task(VibeAssignRequest {
                worker_id: w_spawn,
                flavor: VibeCliFlavor::Good,
                task: "Initial spawn".to_owned(),
                model_hint: None,
                allowed_paths: Vec::new(),
            })
            .await
    });
    spawn_gate.entered.notified().await;

    let starting_err = start_director
        .assign_task(VibeAssignRequest {
            worker_id: worker_starting.clone(),
            flavor: VibeCliFlavor::Good,
            task: "Racing assign during spawn".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap_err();
    assert!(matches!(
        starting_err,
        AdvancedMiddlewareError::InvalidWorkerState {
            ref state,
            ref action,
            ..
        } if state == "starting" && action == "assign"
    ));
    assert_eq!(start_mesh.dispatch_calls.load(Ordering::SeqCst), 0);
    spawn_gate.release.notify_one();
    assert_eq!(spawn_task.await.unwrap().unwrap().turn_number, 1);

    // 3. Killing a `Starting` worker while `spawn_worker` is in flight must terminate the newly
    //    spawned worker in the mesh once `spawn_worker` completes (zero leaked live workers).
    let leak_mesh = Arc::new(TrackingRaceMesh::new());
    let leak_director = Arc::new(
        VibeDirector::new(
            sample_identity(),
            Arc::clone(&leak_mesh) as _,
            VibeDirectorConfig::default(),
        )
        .unwrap(),
    );
    let worker_leak = WorkerSessionId::new("worker-no-leak").unwrap();
    let leak_spawn_gate = leak_mesh.arm_spawn_gate();
    let dir_leak = Arc::clone(&leak_director);
    let w_leak = worker_leak.clone();
    let leak_task = tokio::spawn(async move {
        dir_leak
            .assign_task(VibeAssignRequest {
                worker_id: w_leak,
                flavor: VibeCliFlavor::Fast,
                task: "Killed while spawning".to_owned(),
                model_hint: None,
                allowed_paths: Vec::new(),
            })
            .await
    });
    leak_spawn_gate.entered.notified().await;
    leak_director
        .kill_worker(&worker_leak, "explicit-kill")
        .await
        .unwrap();
    leak_spawn_gate.release.notify_one();
    assert!(matches!(
        leak_task.await.unwrap().unwrap_err(),
        AdvancedMiddlewareError::InvalidWorkerState {
            ref state,
            ..
        } if state == "dead"
    ));
    assert!(
        leak_mesh.live_worker_ids().is_empty(),
        "mesh must not retain a live worker after spawn raced with kill_worker"
    );

    // 4. `exit_vibe_mode` switches to Normal before awaiting teardown so concurrent `assign_task`
    //    cannot spawn a surviving worker.
    let exit_mesh = Arc::new(TrackingRaceMesh::new());
    let exit_director = Arc::new(
        VibeDirector::new(
            sample_identity(),
            Arc::clone(&exit_mesh) as _,
            VibeDirectorConfig::default(),
        )
        .unwrap(),
    );
    let w1 = WorkerSessionId::new("worker-exit-1").unwrap();
    let w2 = WorkerSessionId::new("worker-exit-2").unwrap();
    exit_director
        .assign_task(VibeAssignRequest {
            worker_id: w1.clone(),
            flavor: VibeCliFlavor::Fast,
            task: "Active before exit".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap();

    let term_gate = exit_mesh.arm_terminate_gate();
    let dir_exit = Arc::clone(&exit_director);
    let exit_task = tokio::spawn(async move { dir_exit.exit_vibe_mode().await });
    term_gate.entered.notified().await;

    let late_spawn_err = exit_director
        .assign_task(VibeAssignRequest {
            worker_id: w2,
            flavor: VibeCliFlavor::Fast,
            task: "Must not spawn during exit_vibe_mode".to_owned(),
            model_hint: None,
            allowed_paths: Vec::new(),
        })
        .await
        .unwrap_err();
    assert!(matches!(
        late_spawn_err,
        AdvancedMiddlewareError::InvalidConstraint(_)
    ));

    term_gate.release.notify_one();
    let killed = exit_task.await.unwrap().unwrap();
    assert_eq!(killed, vec![w1]);
    assert_eq!(exit_director.mode().unwrap(), AgentMode::Normal);
    assert_eq!(exit_mesh.live_worker_ids().len(), 0);
    assert_eq!(
        exit_director.status(None).await.unwrap().live_worker_count,
        0
    );
}
