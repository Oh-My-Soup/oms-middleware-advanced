//! Confined auto-learning and managed-skill lifecycle (`autolearn`).
//!
//! Provides [`AutolearnManager`], [`LearnTool`], [`ManageSkillTool`], and
//! [`AutolearnController`]. Every managed skill file (`<skill-name>/SKILL.md`) is strictly
//! confined inside an isolated `managed-skills/` directory backed by
//! [`oms_platform_fs_safe::SafeDir`], rejecting symlinks, path escapes, non-Markdown targets,
//! prompt-injection control sequences, and executable/script payloads (`R13`).

#![cfg(feature = "autolearn")]

mod confined_dir;
mod controller;
mod manager;
mod tools;
mod validation;

pub use self::{
    controller::{
        AutolearnController, AutolearnControllerConfig, AutolearnTurnSnapshot,
        DEFAULT_AUTOLEARN_MIN_TOOL_CALLS, TurnCaptureDecision, build_autolearn_instructions,
    },
    manager::{
        AutolearnConfig, AutolearnManager, CreateSkillRequest, MANAGED_SKILLS_DIR_NAME,
        MANAGED_SKILLS_PROVIDER_ID, MAX_MANAGED_SKILLS, ManagedSkill, ManagedSkillRecord,
        PrunePolicy, PruneReport, UpdateSkillRequest,
    },
    tools::{
        InMemoryLessonStore, LEARN_TOOL_ID, LearnInput, LearnSkillAction, LearnSkillPayload,
        LearnTool, LessonReceipt, LessonScope, LessonStore, MANAGE_SKILL_TOOL_ID, MAX_LESSON_BYTES,
        MAX_LESSON_CONTEXT_BYTES, ManageSkillAction, ManageSkillInput, ManageSkillTool,
        StoredLesson,
    },
    validation::{
        MANAGED_SKILL_FILENAME, MANAGED_SKILL_PROVENANCE_KEY, MAX_MANAGED_SKILL_BYTES,
        MAX_MANAGED_SKILL_DESCRIPTION_BYTES, MAX_MANAGED_SKILL_NAME_LEN, MAX_PROVENANCE_ENTRIES,
        ManagedSkillGenerator, ManagedSkillName, ManagedSkillOrigin, ManagedSkillProvenance,
        ParsedSkillMarkdown, parse_skill_markdown, render_skill_markdown,
        sanitize_managed_description, validate_skill_body_safe,
    },
};
