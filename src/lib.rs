//! `oms-middleware-advanced` — Opt-in advanced OMS v2 Slot 5 middlewares and modes
//! (`RFC-0001`, `RFC-0002`, `RFC-0003`).
//!
//! Each subsystem is cleanly isolated into its own module and optional Cargo feature (all enabled
//! by default in this opt-in crate):
//!
//! 1. `auto_thinking`: deterministic offline + pluggable LLM complexity classifier mapping
//!    `EffortPolicy::Auto` -> concrete `ThinkingEffort` (`Low`, `Medium`, `High`, `Max`).
//! 2. `advisor`: second-model turn review hook (`AdvisorMiddleware`), `WATCHDOG.yml` loader
//!    (`WatchdogConfig`), anti-flood emission guard, `AdviseTool` (`oms_sdk::Tool`), and
//!    `/advisor` + `--advisor` command/flag parsers.
//! 3. `autolearn`: `AutolearnManager`, `LearnTool`, `ManageSkillTool`, and `AutolearnController`
//!    authoring, validating, listing, and pruning learned skills strictly confined inside an
//!    isolated `managed-skills/` directory backed by `oms_platform_fs_safe::SafeDir` (`R13`).
//! 4. `vibe`: `VibeDirector` (`AgentMode::Vibe`) enforcing strict read-only tool gating on the
//!    director while orchestrating persistent worker sessions over mesh-compatible traits
//!    (`VibeWorkerMesh`) with `vibe_assign`, `vibe_status`, `vibe_review`, and `/vibe`.

#![forbid(unsafe_code)]

#[cfg(feature = "advisor")]
pub mod advisor;
#[cfg(feature = "auto_thinking")]
pub mod auto_thinking;
#[cfg(feature = "autolearn")]
pub mod autolearn;
pub mod error;
pub mod redaction;
#[cfg(any(feature = "advisor", feature = "vibe"))]
mod tool_class;
#[cfg(feature = "vibe")]
pub mod vibe;
#[cfg(any(feature = "advisor", feature = "autolearn"))]
mod yaml_subset;

#[cfg(feature = "advisor")]
pub use advisor::{
    ADVISE_TOOL_ID, ADVISOR_DEFAULT_BUDGET_PER_UPDATE, ADVISOR_DEFAULT_HISTORY_CAPACITY,
    ADVISOR_DEFAULT_TOOLS, ADVISOR_MAX_BUDGET_PER_UPDATE, AdviseDetails, AdviseInput, AdviseTool,
    AdvisorAdmission, AdvisorBudgetConfig, AdvisorCliOverride, AdvisorCommand,
    AdvisorCommandOutcome, AdvisorDeliveryChannel, AdvisorEmissionGuard, AdvisorMiddleware,
    AdvisorMiddlewareStateSnapshot, AdvisorNote, AdvisorNoteSink, AdvisorReviewMode,
    AdvisorReviewer, AdvisorRuntimeStatus, AdvisorSessionScope, AdvisorSeverity, AdvisorSlug,
    AdvisorSpec, AdvisorSuppressionReason, AdvisorSyncBacklog, AdvisorTurnReviewBatch,
    AdvisorVerdict, AdvisorVerdictKind, DEFAULT_MAX_ADVISOR_INVOCATIONS_PER_RUN,
    DEFAULT_MAX_ADVISOR_INVOCATIONS_PER_SESSION, DeliveryRoutingContext,
    MAX_ADVISOR_DELIVERED_NOTES, MAX_ADVISOR_INVOCATIONS_LIMIT, MAX_ADVISORS_IN_WATCHDOG,
    MAX_WATCHDOG_YAML_BYTES, PrimaryTurnState, ReviewSkipReason, ReviewerOutput, TurnReviewContext,
    WatchdogConfig, compare_advisor_notes, format_advisor_batch_content,
    is_interrupt_immune_turn_active, normalize_advisor_note, parse_advisor_cli_flag,
    parse_advisor_slash_command, resolve_advisor_delivery_channel, slugify_advisor_name,
};
#[cfg(feature = "auto_thinking")]
pub use auto_thinking::{
    AutoThinkingClassifier, AutoThinkingConfig, ClassificationSource, ComplexitySignals,
    ComplexityThresholds, EffortDecision, LlmClassificationRequest, LlmClassificationResponse,
    LlmEffortClassifier, LocalDifficultyBucket, MAX_PROMPT_SCAN_BYTES, MAX_REFERENCED_FILES,
    TurnComplexityInput, clamp_effort_to_supported, extract_complexity_signals,
};
#[cfg(feature = "autolearn")]
pub use autolearn::{
    AutolearnConfig, AutolearnController, AutolearnControllerConfig, AutolearnManager,
    AutolearnTurnSnapshot, CreateSkillRequest, DEFAULT_AUTOLEARN_MIN_TOOL_CALLS,
    InMemoryLessonStore, LEARN_TOOL_ID, LearnInput, LearnSkillAction, LearnSkillPayload, LearnTool,
    LessonReceipt, LessonScope, LessonStore, MANAGE_SKILL_TOOL_ID, MANAGED_SKILL_FILENAME,
    MANAGED_SKILL_PROVENANCE_KEY, MANAGED_SKILLS_DIR_NAME, MANAGED_SKILLS_PROVIDER_ID,
    MAX_LESSON_BYTES, MAX_LESSON_CONTEXT_BYTES, MAX_MANAGED_SKILL_BYTES,
    MAX_MANAGED_SKILL_DESCRIPTION_BYTES, MAX_MANAGED_SKILL_NAME_LEN, MAX_MANAGED_SKILLS,
    MAX_PROVENANCE_ENTRIES, ManageSkillAction, ManageSkillInput, ManageSkillTool, ManagedSkill,
    ManagedSkillGenerator, ManagedSkillName, ManagedSkillOrigin, ManagedSkillProvenance,
    ManagedSkillRecord, ParsedSkillMarkdown, PrunePolicy, PruneReport, StoredLesson,
    TurnCaptureDecision, UpdateSkillRequest, build_autolearn_instructions, parse_skill_markdown,
    render_skill_markdown, sanitize_managed_description, validate_skill_body_safe,
};
pub use error::AdvancedMiddlewareError;
pub use redaction::{REDACTED_PLACEHOLDER, redact_sensitive_text};
#[cfg(feature = "vibe")]
pub use vibe::{
    AgentMode, AssignmentId, InMemoryWorkerMesh, MAX_VIBE_ALLOWED_PATH_BYTES,
    MAX_VIBE_ALLOWED_PATHS, MAX_VIBE_ASSIGNMENTS_PER_WORKER, MAX_VIBE_LIFECYCLE_EVENTS,
    MAX_VIBE_MODEL_HINT_BYTES, MAX_VIBE_TASK_BYTES, MAX_VIBE_WORKERS, MAX_WORKER_SESSION_ID_LEN,
    VIBE_ASSIGN_TOOL_ID, VIBE_DIRECTOR_TOOL_IDS, VIBE_REVIEW_TOOL_ID, VIBE_STATUS_TOOL_ID,
    VibeAssignInput, VibeAssignOutcome, VibeAssignRequest, VibeAssignTool, VibeCliFlavor,
    VibeCommand, VibeCommandOutcome, VibeDirector, VibeDirectorConfig, VibeDispatchAck,
    VibeDispatchMode, VibeKillOutcome, VibeLifecycleEvent, VibeReviewInput, VibeReviewOutcome,
    VibeReviewRequest, VibeReviewTool, VibeStatusInput, VibeStatusReport, VibeStatusTool,
    VibeTombstoneReason, VibeTurnStatus, VibeWorkerDispatch, VibeWorkerExecutor, VibeWorkerMesh,
    VibeWorkerSpawnSpec, VibeWorkerTurnResult, WorkerReviewVerdict, WorkerRuntimeInfo,
    WorkerSessionId, WorkerState, create_vibe_tools, parse_vibe_command,
};

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const MODULE_ID: &str = "oms/middleware-advanced";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-middleware-advanced`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Embedded `oms-module.toml` manifest for this opt-in middleware crate.
pub fn module_manifest_toml() -> &'static str {
    include_str!("../oms-module.toml")
}

#[cfg(test)]
mod tests {
    use oms_contracts::{ContractSlot, ModuleManifest};

    use super::*;

    #[test]
    fn embedded_module_manifest_validates_for_middleware_and_tool_slots() {
        let manifest = ModuleManifest::from_toml_str(module_manifest_toml()).unwrap();
        assert_eq!(manifest.module_id.as_str(), MODULE_ID);
        assert_eq!(manifest.publisher_id.as_str(), PUBLISHER_ID);
        assert_eq!(manifest.module_package_version.to_string(), MODULE_VERSION);
        manifest.check_host_compatibility().unwrap();
        assert!(
            manifest
                .compatible_interface(ContractSlot::Middleware)
                .is_ok()
        );
        assert!(manifest.compatible_interface(ContractSlot::Tool).is_ok());
    }
}
