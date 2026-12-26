//! [`LearnTool`], [`ManageSkillTool`] (`oms_sdk::Tool`), and pluggable [`LessonStore`].

use std::{
    fmt,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, BranchId, CapabilitySpec, ContentBlock, FsConstraints, MountMode,
    ResourceHandleId, SchedulingClass, SessionId, SpeculationClass, ToolDescriptor, ToolInvocation,
    ToolOutput,
};
use oms_sdk::{Clock, SdkError, SystemClock, Tool, ToolExecutionContext};
use serde::{Deserialize, Serialize};

use crate::{
    autolearn::{
        manager::{
            AutolearnManager, CreateSkillRequest, MANAGED_SKILLS_DIR_NAME, PrunePolicy,
            UpdateSkillRequest,
        },
        validation::{
            MAX_MANAGED_SKILL_BYTES, ManagedSkillGenerator, ManagedSkillName, ManagedSkillOrigin,
        },
    },
    error::AdvancedMiddlewareError,
    redaction::redact_sensitive_text,
};

/// Canonical tool identifier for [`LearnTool`].
pub const LEARN_TOOL_ID: &str = "learn";

/// Canonical tool identifier for [`ManageSkillTool`].
pub const MANAGE_SKILL_TOOL_ID: &str = "manage_skill";

/// Default maximum lesson bytes stored via [`LearnTool`] (`CS-37`).
pub const MAX_LESSON_BYTES: usize = 16 * 1024;

/// Maximum UTF-8 byte length of optional `context` stored via [`LearnTool`] (`CS-37`).
pub const MAX_LESSON_CONTEXT_BYTES: usize = 16 * 1024;

/// Maximum lessons retained in [`InMemoryLessonStore`] (`CS-37`).
const MAX_IN_MEMORY_LESSONS: usize = 512;

/// Canonical resource handle ID identifying the isolated `managed-skills/` root.
const MANAGED_SKILLS_ROOT_HANDLE: &str = "oms-managed-skills";

/// Storage scope for a durable lesson captured via [`LearnTool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LessonScope {
    #[default]
    Project,
    Global,
}

/// Durable lesson payload passed to [`LessonStore`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredLesson {
    pub memory: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    pub scope: LessonScope,
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub stored_at_unix_ms: u64,
}

impl fmt::Debug for StoredLesson {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StoredLesson")
            .field("memory", &redact_sensitive_text(&self.memory))
            .field(
                "context",
                &self.context.as_deref().map(redact_sensitive_text),
            )
            .field("scope", &self.scope)
            .field("session_id", &self.session_id)
            .field("branch_id", &self.branch_id)
            .field("stored_at_unix_ms", &self.stored_at_unix_ms)
            .finish()
    }
}

/// Receipt returned by [`LessonStore::store_lesson`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LessonReceipt {
    pub lesson_id: String,
    pub scope: LessonScope,
    pub queued: bool,
}

/// Pluggable durable lesson persistence backend consumed by [`LearnTool`].
#[async_trait]
pub trait LessonStore: Send + Sync {
    /// Persist or enqueue a reusable lesson.
    async fn store_lesson(
        &self,
        lesson: StoredLesson,
    ) -> Result<LessonReceipt, AdvancedMiddlewareError>;
}

/// Bounded in-memory [`LessonStore`] suitable for tests and standalone integrations.
#[derive(Debug, Default)]
pub struct InMemoryLessonStore {
    lessons: Mutex<Vec<StoredLesson>>,
}

impl InMemoryLessonStore {
    /// Return a snapshot of all lessons stored so far.
    pub fn snapshot(&self) -> Vec<StoredLesson> {
        self.lessons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

#[async_trait]
impl LessonStore for InMemoryLessonStore {
    async fn store_lesson(
        &self,
        lesson: StoredLesson,
    ) -> Result<LessonReceipt, AdvancedMiddlewareError> {
        if lesson.memory.len() > MAX_LESSON_BYTES {
            return Err(AdvancedMiddlewareError::LimitExceeded {
                resource: "lesson_memory_bytes",
                max: MAX_LESSON_BYTES,
                actual: lesson.memory.len(),
            });
        }
        if let Some(context) = &lesson.context {
            if context.len() > MAX_LESSON_CONTEXT_BYTES {
                return Err(AdvancedMiddlewareError::LimitExceeded {
                    resource: "lesson_context_bytes",
                    max: MAX_LESSON_CONTEXT_BYTES,
                    actual: context.len(),
                });
            }
        }
        let mut guard = self
            .lessons
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("in_memory_lesson_store"))?;
        if guard.len() >= MAX_IN_MEMORY_LESSONS {
            return Err(AdvancedMiddlewareError::LimitExceeded {
                resource: "in_memory_lessons",
                max: MAX_IN_MEMORY_LESSONS,
                actual: guard.len().saturating_add(1),
            });
        }
        let next_idx = guard.len().saturating_add(1);
        let scope = lesson.scope;
        guard.push(lesson);
        Ok(LessonReceipt {
            lesson_id: format!("lesson-{next_idx}"),
            scope,
            queued: false,
        })
    }
}

/// Skill write action inside [`LearnTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LearnSkillAction {
    Create,
    Update,
}

/// Optional managed skill authoring payload attached to [`LearnInput`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LearnSkillPayload {
    pub action: LearnSkillAction,
    pub name: String,
    pub description: String,
    pub body: String,
}

/// Structured input arguments accepted by [`LearnTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LearnInput {
    pub memory: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    #[serde(default)]
    pub scope: LessonScope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill: Option<LearnSkillPayload>,
}

/// Validated managed-skill write prepared before committing a lesson in [`LearnTool::execute`].
enum PreparedSkillWrite {
    Create(CreateSkillRequest),
    Update(UpdateSkillRequest),
}

/// Slot 3 [`oms_sdk::Tool`] capturing reusable lessons and optionally authoring/updating a
/// confined managed skill inside `managed-skills/`.
pub struct LearnTool {
    manager: Arc<AutolearnManager>,
    lesson_store: Arc<dyn LessonStore>,
    project_label: Option<String>,
    clock: Arc<dyn Clock>,
}

impl fmt::Debug for LearnTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LearnTool")
            .field("project_label", &self.project_label)
            .finish_non_exhaustive()
    }
}

impl LearnTool {
    /// Construct a [`LearnTool`] backed by `manager` and `lesson_store`.
    pub fn new(
        manager: Arc<AutolearnManager>,
        lesson_store: Arc<dyn LessonStore>,
        project_label: Option<String>,
    ) -> Self {
        Self {
            manager,
            lesson_store,
            project_label,
            clock: Arc::new(SystemClock),
        }
    }

    /// Override the clock for deterministic timestamps in tests.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }
}

#[async_trait]
impl Tool for LearnTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: LEARN_TOOL_ID.to_owned(),
            description: "Capture a durable lesson to memory and optionally create or update an isolated managed skill inside `managed-skills/`.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "required": ["memory"],
                "additionalProperties": false,
                "properties": {
                    "memory": { "type": "string", "description": "Durable, self-contained lesson (what, when, why)." },
                    "context": { "type": "string", "description": "Optional source context." },
                    "scope": { "type": "string", "enum": ["project", "global"] },
                    "skill": {
                        "type": "object",
                        "required": ["action", "name", "description", "body"],
                        "additionalProperties": false,
                        "properties": {
                            "action": { "type": "string", "enum": ["create", "update"] },
                            "name": { "type": "string" },
                            "description": { "type": "string" },
                            "body": { "type": "string" }
                        }
                    }
                }
            }),
            scheduling_class: SchedulingClass::Write,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Medium,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![
                CapabilitySpec::SessionAppend {
                    session_scope: None,
                },
                managed_skills_write_cap(),
            ],
        }
    }

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        let input: LearnInput = serde_json::from_value(arguments.clone()).map_err(|err| {
            SdkError::InvalidArgument(format!(
                "invalid learn arguments: {}",
                redact_sensitive_text(&err.to_string())
            ))
        })?;
        let mut caps = vec![CapabilitySpec::SessionAppend {
            session_scope: None,
        }];
        if input.skill.is_some() {
            caps.push(managed_skills_write_cap());
        }
        Ok(caps)
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        _ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let input: LearnInput =
            serde_json::from_value(invocation.arguments_json).map_err(|err| {
                SdkError::InvalidArgument(format!(
                    "invalid learn arguments: {}",
                    redact_sensitive_text(&err.to_string())
                ))
            })?;

        if input.memory.len() > MAX_LESSON_BYTES {
            return Err(SdkError::InvalidArgument(format!(
                "lesson byte length {} exceeds max {MAX_LESSON_BYTES}",
                input.memory.len()
            )));
        }
        let memory = input.memory.trim();
        if memory.is_empty() {
            return Err(SdkError::InvalidArgument(
                "learn tool requires a non-empty `memory` lesson".to_owned(),
            ));
        }

        let context = match input.context {
            Some(raw_context) => {
                if raw_context.len() > MAX_LESSON_CONTEXT_BYTES {
                    return Err(SdkError::InvalidArgument(format!(
                        "lesson context byte length {} exceeds max {MAX_LESSON_CONTEXT_BYTES}",
                        raw_context.len()
                    )));
                }
                let trimmed = raw_context.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            }
            None => None,
        };

        let now_ms = self.clock.now_unix_ms();

        // Validate any attached managed-skill payload and manager preconditions BEFORE mutating
        // `lesson_store` so invalid, shadowed, or R13-rejected invocations fail cleanly without
        // partial side effects.
        let prepared_skill = if let Some(skill_payload) = input.skill {
            let skill_name = self
                .manager
                .validate_skill_target(&skill_payload.name)
                .map_err(map_autolearn_error)?;
            let origin = ManagedSkillOrigin {
                generator: ManagedSkillGenerator::Learn,
                session_id: Some(invocation.session_id.to_string()),
                project: self.project_label.clone(),
            };
            let prepared = match skill_payload.action {
                LearnSkillAction::Create => {
                    let req = CreateSkillRequest {
                        name: skill_name,
                        description: skill_payload.description,
                        body: skill_payload.body,
                        origin,
                    };
                    self.manager
                        .validate_create_skill(&req, now_ms)
                        .map_err(map_autolearn_error)?;
                    PreparedSkillWrite::Create(req)
                }
                LearnSkillAction::Update => {
                    let req = UpdateSkillRequest {
                        name: skill_name,
                        description: skill_payload.description,
                        body: skill_payload.body,
                        origin,
                    };
                    self.manager
                        .validate_update_skill(&req, now_ms)
                        .map_err(map_autolearn_error)?;
                    PreparedSkillWrite::Update(req)
                }
            };
            Some((skill_payload.action, prepared))
        } else {
            None
        };

        let receipt = self
            .lesson_store
            .store_lesson(StoredLesson {
                memory: memory.to_owned(),
                context,
                scope: input.scope,
                session_id: invocation.session_id,
                branch_id: invocation.branch_id,
                stored_at_unix_ms: now_ms,
            })
            .await
            .map_err(map_autolearn_error)?;

        let Some((action, prepared)) = prepared_skill else {
            let details_json = serde_json::json!({
                "lesson_id": receipt.lesson_id,
                "scope": receipt.scope,
                "skill": serde_json::Value::Null,
            });
            return Ok(ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: format!("Lesson stored (`{}`).", receipt.lesson_id),
                }],
                details_json,
                is_error: false,
                artifacts: Vec::new(),
            });
        };

        let record = match prepared {
            PreparedSkillWrite::Create(req) => self
                .manager
                .create_skill(&req, now_ms)
                .map_err(map_autolearn_error)?,
            PreparedSkillWrite::Update(req) => self
                .manager
                .update_skill(&req, now_ms)
                .map_err(map_autolearn_error)?,
        };

        let verb = match action {
            LearnSkillAction::Create => "Created",
            LearnSkillAction::Update => "Updated",
        };
        let details_json = serde_json::json!({
            "lesson_id": receipt.lesson_id,
            "scope": receipt.scope,
            "skill": record.name,
            "relative_path": record.relative_path,
            "action": action,
        });
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text {
                text: format!(
                    "Lesson stored (`{}`). {verb} managed skill `{}` ({MANAGED_SKILLS_DIR_NAME}/{}).",
                    receipt.lesson_id, record.name, record.relative_path
                ),
            }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

/// Supported actions on [`ManageSkillTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManageSkillAction {
    Create,
    Update,
    Read,
    List,
    Delete,
    Prune,
}

/// Structured input arguments accepted by [`ManageSkillTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManageSkillInput {
    pub action: ManageSkillAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_skills: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_age_ms: Option<u64>,
    #[serde(default)]
    pub dry_run: bool,
}

/// Slot 3 [`oms_sdk::Tool`] performing confined CRUD, listing, and pruning on `managed-skills/`.
pub struct ManageSkillTool {
    manager: Arc<AutolearnManager>,
    project_label: Option<String>,
    clock: Arc<dyn Clock>,
}

impl fmt::Debug for ManageSkillTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ManageSkillTool")
            .field("project_label", &self.project_label)
            .finish_non_exhaustive()
    }
}

impl ManageSkillTool {
    /// Construct a [`ManageSkillTool`] backed by `manager`.
    pub fn new(manager: Arc<AutolearnManager>, project_label: Option<String>) -> Self {
        Self {
            manager,
            project_label,
            clock: Arc::new(SystemClock),
        }
    }

    /// Override the clock for deterministic timestamps in tests.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }
}

#[async_trait]
impl Tool for ManageSkillTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: MANAGE_SKILL_TOOL_ID.to_owned(),
            description: "Create, update, read, list, delete, or prune isolated managed skills strictly inside `managed-skills/`.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "required": ["action"],
                "additionalProperties": false,
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "update", "read", "list", "delete", "prune"]
                    },
                    "name": { "type": "string", "description": "Kebab-case skill name." },
                    "description": { "type": "string", "description": "One-line description (required for create/update)." },
                    "body": { "type": "string", "description": "Markdown body without frontmatter (required for create/update)." },
                    "max_skills": { "type": "integer", "minimum": 0, "description": "Retention cap for `prune`." },
                    "max_age_ms": { "type": "integer", "minimum": 0, "description": "Age cutoff in ms for `prune`." },
                    "dry_run": { "type": "boolean", "description": "Preview `prune` without deleting." }
                }
            }),
            scheduling_class: SchedulingClass::Write,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Medium,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![managed_skills_write_cap()],
        }
    }

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        let input: ManageSkillInput = serde_json::from_value(arguments.clone()).map_err(|err| {
            SdkError::InvalidArgument(format!(
                "invalid manage_skill arguments: {}",
                redact_sensitive_text(&err.to_string())
            ))
        })?;
        match input.action {
            ManageSkillAction::Read | ManageSkillAction::List => {
                Ok(vec![managed_skills_read_cap()])
            }
            ManageSkillAction::Prune if input.dry_run => Ok(vec![managed_skills_read_cap()]),
            ManageSkillAction::Create
            | ManageSkillAction::Update
            | ManageSkillAction::Delete
            | ManageSkillAction::Prune => Ok(vec![managed_skills_write_cap()]),
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        _ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let input: ManageSkillInput =
            serde_json::from_value(invocation.arguments_json).map_err(|err| {
                SdkError::InvalidArgument(format!(
                    "invalid manage_skill arguments: {}",
                    redact_sensitive_text(&err.to_string())
                ))
            })?;
        let now_ms = self.clock.now_unix_ms();

        match input.action {
            ManageSkillAction::Create => {
                let name = require_skill_name(&self.manager, input.name.as_deref())?;
                let description = input.description.ok_or_else(|| {
                    SdkError::InvalidArgument("`create` requires `description`".to_owned())
                })?;
                let body = input.body.ok_or_else(|| {
                    SdkError::InvalidArgument("`create` requires `body`".to_owned())
                })?;
                let record = self
                    .manager
                    .create_skill(
                        &CreateSkillRequest {
                            name,
                            description,
                            body,
                            origin: ManagedSkillOrigin {
                                generator: ManagedSkillGenerator::ManageSkill,
                                session_id: Some(invocation.session_id.to_string()),
                                project: self.project_label.clone(),
                            },
                        },
                        now_ms,
                    )
                    .map_err(map_autolearn_error)?;
                let text = format!(
                    "Created managed skill `{}` ({MANAGED_SKILLS_DIR_NAME}/{}).",
                    record.name, record.relative_path
                );
                let details_json = serde_json::to_value(record)
                    .map_err(|err| SdkError::Internal(format!("serialize skill record: {err}")))?;
                Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text { text }],
                    details_json,
                    is_error: false,
                    artifacts: Vec::new(),
                })
            }
            ManageSkillAction::Update => {
                let name = require_skill_name(&self.manager, input.name.as_deref())?;
                let description = input.description.ok_or_else(|| {
                    SdkError::InvalidArgument("`update` requires `description`".to_owned())
                })?;
                let body = input.body.ok_or_else(|| {
                    SdkError::InvalidArgument("`update` requires `body`".to_owned())
                })?;
                let record = self
                    .manager
                    .update_skill(
                        &UpdateSkillRequest {
                            name,
                            description,
                            body,
                            origin: ManagedSkillOrigin {
                                generator: ManagedSkillGenerator::ManageSkill,
                                session_id: Some(invocation.session_id.to_string()),
                                project: self.project_label.clone(),
                            },
                        },
                        now_ms,
                    )
                    .map_err(map_autolearn_error)?;
                let text = format!(
                    "Updated managed skill `{}` ({MANAGED_SKILLS_DIR_NAME}/{}).",
                    record.name, record.relative_path
                );
                let details_json = serde_json::to_value(record)
                    .map_err(|err| SdkError::Internal(format!("serialize skill record: {err}")))?;
                Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text { text }],
                    details_json,
                    is_error: false,
                    artifacts: Vec::new(),
                })
            }
            ManageSkillAction::Read => {
                let name = require_skill_name(&self.manager, input.name.as_deref())?;
                let skill = self
                    .manager
                    .read_skill(&name)
                    .map_err(map_autolearn_error)?;
                let text = format!(
                    "# {}\n{}\n\n{}",
                    skill.record.name, skill.record.description, skill.body
                );
                let details_json = serde_json::to_value(skill)
                    .map_err(|err| SdkError::Internal(format!("serialize skill: {err}")))?;
                Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text { text }],
                    details_json,
                    is_error: false,
                    artifacts: Vec::new(),
                })
            }
            ManageSkillAction::List => {
                let skills = self.manager.list_skills().map_err(map_autolearn_error)?;
                let text = if skills.is_empty() {
                    "No managed skills stored.".to_owned()
                } else {
                    skills
                        .iter()
                        .map(|item| format!("- `{}`: {}", item.name, item.description))
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                let details_json = serde_json::to_value(skills)
                    .map_err(|err| SdkError::Internal(format!("serialize skill list: {err}")))?;
                Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text { text }],
                    details_json,
                    is_error: false,
                    artifacts: Vec::new(),
                })
            }
            ManageSkillAction::Delete => {
                let name = require_skill_name(&self.manager, input.name.as_deref())?;
                self.manager
                    .delete_skill(&name)
                    .map_err(map_autolearn_error)?;
                Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text {
                        text: format!("Deleted managed skill `{name}`."),
                    }],
                    details_json: serde_json::json!({ "action": "delete", "name": name }),
                    is_error: false,
                    artifacts: Vec::new(),
                })
            }
            ManageSkillAction::Prune => {
                let report = self
                    .manager
                    .prune_skills(
                        &PrunePolicy {
                            max_skills: input.max_skills,
                            max_age_ms: input.max_age_ms,
                            dry_run: input.dry_run,
                        },
                        now_ms,
                    )
                    .map_err(map_autolearn_error)?;
                let text = format!(
                    "Prune complete (dry_run={}): pruned {} skill(s), kept {} skill(s).",
                    report.dry_run,
                    report.pruned.len(),
                    report.kept.len()
                );
                let details_json = serde_json::to_value(report)
                    .map_err(|err| SdkError::Internal(format!("serialize prune report: {err}")))?;
                Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text { text }],
                    details_json,
                    is_error: false,
                    artifacts: Vec::new(),
                })
            }
        }
    }
}

fn require_skill_name(
    manager: &AutolearnManager,
    raw: Option<&str>,
) -> Result<ManagedSkillName, SdkError> {
    let raw_name = raw.ok_or_else(|| {
        SdkError::InvalidArgument("managed skill action requires `name`".to_owned())
    })?;
    manager
        .validate_skill_target(raw_name)
        .map_err(map_autolearn_error)
}

fn managed_skills_read_cap() -> CapabilitySpec {
    let constraints = FsConstraints {
        max_read_bytes: Some(u64::try_from(MAX_MANAGED_SKILL_BYTES).unwrap_or(u64::MAX)),
        allow_list_dir: true,
        allow_subdirectories: true,
        allowed_extensions: vec!["md".to_owned()],
    };
    match ResourceHandleId::new(MANAGED_SKILLS_ROOT_HANDLE) {
        Ok(root_handle) => CapabilitySpec::FsRead {
            root_handle,
            subpath: None,
            constraints,
        },
        Err(_) => CapabilitySpec::SessionRead {
            session_scope: None,
        },
    }
}

fn managed_skills_write_cap() -> CapabilitySpec {
    match ResourceHandleId::new(MANAGED_SKILLS_ROOT_HANDLE) {
        Ok(root_handle) => CapabilitySpec::FsWrite {
            root_handle,
            subpath: None,
            max_write_bytes: Some(u64::try_from(MAX_MANAGED_SKILL_BYTES).unwrap_or(u64::MAX)),
        },
        Err(_) => CapabilitySpec::SessionAppend {
            session_scope: None,
        },
    }
}

fn map_autolearn_error(err: AdvancedMiddlewareError) -> SdkError {
    match err {
        AdvancedMiddlewareError::PathConfinedViolation { .. }
        | AdvancedMiddlewareError::ExecutablePayloadRejected { .. } => {
            SdkError::CapabilityDenied(err.to_string())
        }
        AdvancedMiddlewareError::SkillNotFound { .. } => SdkError::NotFound(err.to_string()),
        AdvancedMiddlewareError::InvalidIdentifier { .. }
        | AdvancedMiddlewareError::InvalidConstraint(_)
        | AdvancedMiddlewareError::SkillAlreadyExists { .. }
        | AdvancedMiddlewareError::AuthoredSkillShadowed { .. }
        | AdvancedMiddlewareError::LimitExceeded { .. } => {
            SdkError::InvalidArgument(err.to_string())
        }
        other => SdkError::Internal(other.to_string()),
    }
}
