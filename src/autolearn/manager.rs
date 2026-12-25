//! [`AutolearnManager`] enforcing strictly confined CRUD, validation, listing, and pruning of
//! learned skills inside an isolated `managed-skills/` directory backed by
//! [`oms_platform_fs_safe::SafeDir`].

use std::{
    collections::BTreeSet,
    fmt, io,
    path::{Component, Path, PathBuf},
    sync::{
        Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use oms_platform_fs_safe::{EntryKind, FsSafeError, SafeDir, is_reserved_metadata_component};
use serde::{Deserialize, Serialize};

use crate::{
    autolearn::validation::{
        MANAGED_SKILL_FILENAME, MAX_MANAGED_SKILL_BYTES, ManagedSkillName, ManagedSkillOrigin,
        ManagedSkillProvenance, parse_skill_markdown, render_skill_markdown,
    },
    error::AdvancedMiddlewareError,
};

/// Canonical isolated subdirectory name holding auto-managed skills.
pub const MANAGED_SKILLS_DIR_NAME: &str = "managed-skills";

/// Provider identity stamped on discovered managed skills to distinguish them from authored ones.
pub const MANAGED_SKILLS_PROVIDER_ID: &str = "oms-managed";

/// Default upper bound on total managed skills kept inside `managed-skills/` (`CS-37`).
pub const MAX_MANAGED_SKILLS: usize = 256;

/// Configuration for [`AutolearnManager`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutolearnConfig {
    /// Maximum UTF-8 byte size per managed `SKILL.md` (defaults to `64_000`, capped at `64_000`).
    pub max_skill_bytes: usize,
    /// Maximum total managed skills stored inside `managed-skills/` (defaults to `256`).
    pub max_skills: usize,
    /// Create the leaf `managed-skills/` directory automatically if missing when using `open_dir`.
    pub create_dir_if_missing: bool,
}

impl Default for AutolearnConfig {
    fn default() -> Self {
        Self {
            max_skill_bytes: MAX_MANAGED_SKILL_BYTES,
            max_skills: MAX_MANAGED_SKILLS,
            create_dir_if_missing: true,
        }
    }
}

impl AutolearnConfig {
    /// Validate configuration limits fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), AdvancedMiddlewareError> {
        if self.max_skill_bytes == 0 || self.max_skill_bytes > MAX_MANAGED_SKILL_BYTES {
            return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "max_skill_bytes must be in 1..={MAX_MANAGED_SKILL_BYTES}"
            )));
        }
        if self.max_skills == 0 || self.max_skills > 1_024 {
            return Err(AdvancedMiddlewareError::InvalidConstraint(
                "max_skills must be in 1..=1024".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Request to create a new managed skill inside `managed-skills/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateSkillRequest {
    pub name: ManagedSkillName,
    pub description: String,
    pub body: String,
    pub origin: ManagedSkillOrigin,
}

/// Request to update an existing managed skill inside `managed-skills/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateSkillRequest {
    pub name: ManagedSkillName,
    pub description: String,
    pub body: String,
    pub origin: ManagedSkillOrigin,
}

/// Summary metadata for a managed skill stored on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedSkillRecord {
    pub name: ManagedSkillName,
    pub description: String,
    /// Forward-slash relative path inside `managed-skills/` (`<name>/SKILL.md`).
    pub relative_path: String,
    pub byte_size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<ManagedSkillProvenance>,
}

/// Complete validated managed skill loaded from `managed-skills/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedSkill {
    pub record: ManagedSkillRecord,
    pub body: String,
}

/// Policy governing [`AutolearnManager::prune_skills`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrunePolicy {
    /// Keep at most this many most recently updated skills.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_skills: Option<usize>,
    /// Prune skills whose `updated_at_unix_ms` is older than `now_unix_ms - max_age_ms`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_age_ms: Option<u64>,
    /// If `true`, report skills that would be pruned without deleting them.
    #[serde(default)]
    pub dry_run: bool,
}

/// Outcome of a [`AutolearnManager::prune_skills`] pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PruneReport {
    pub kept: Vec<ManagedSkillName>,
    pub pruned: Vec<ManagedSkillName>,
    pub dry_run: bool,
}

/// Confined manager for learned skills stored exclusively inside an isolated `managed-skills/`
/// directory backed by [`SafeDir`].
pub struct AutolearnManager {
    safe_dir: SafeDir,
    config: AutolearnConfig,
    authored_skill_names: RwLock<BTreeSet<String>>,
    mutation_lock: Mutex<()>,
}

impl fmt::Debug for AutolearnManager {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AutolearnManager")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl AutolearnManager {
    /// Open (and optionally create) an isolated `managed-skills/` directory as a [`SafeDir`].
    ///
    /// Rejects symlinked root directories and symlinked ancestor components fail-closed (`CS-85`),
    /// creating any missing leaf directories strictly relative to an open [`SafeDir`] handle.
    pub fn open_dir(
        managed_skills_dir: &Path,
        config: AutolearnConfig,
    ) -> Result<Self, AdvancedMiddlewareError> {
        config.validate()?;
        ensure_no_symlink_ancestors(managed_skills_dir)?;
        let safe_dir = match SafeDir::open(managed_skills_dir) {
            Ok(dir) => dir,
            Err(FsSafeError::NotFound { .. }) if config.create_dir_if_missing => {
                create_missing_dir_confined(managed_skills_dir)?;
                ensure_no_symlink_ancestors(managed_skills_dir)?;
                SafeDir::open(managed_skills_dir)?
            }
            Err(err) => return Err(err.into()),
        };
        Self::from_safe_dir(safe_dir, config)
    }

    /// Construct an [`AutolearnManager`] directly around an already-opened [`SafeDir`].
    pub fn from_safe_dir(
        safe_dir: SafeDir,
        config: AutolearnConfig,
    ) -> Result<Self, AdvancedMiddlewareError> {
        config.validate()?;
        Ok(Self {
            safe_dir,
            config,
            authored_skill_names: RwLock::new(BTreeSet::new()),
            mutation_lock: Mutex::new(()),
        })
    }

    /// Register user-authored skill names that managed skills must never shadow on creation.
    pub fn set_authored_skill_names(
        &self,
        names: impl IntoIterator<Item = String>,
    ) -> Result<(), AdvancedMiddlewareError> {
        let mut guard = self
            .authored_skill_names
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_authored_names"))?;
        guard.clear();
        for raw in names {
            let trimmed = raw.trim().to_ascii_lowercase();
            if !trimmed.is_empty() {
                guard.insert(trimmed);
            }
        }
        Ok(())
    }

    /// Validate a caller-supplied skill name or confined relative path (`<name>` or
    /// `<name>/SKILL.md`), rejecting path traversal, absolute paths, non-`SKILL.md` targets, and
    /// executable extensions fail-closed (`R13`, `CS-85`).
    pub fn validate_skill_target(
        &self,
        raw_target: &str,
    ) -> Result<ManagedSkillName, AdvancedMiddlewareError> {
        let trimmed = raw_target.trim();
        if trimmed.is_empty() {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "managed_skill_target",
                reason: "target must not be empty".to_owned(),
            });
        }
        if trimmed.starts_with('/')
            || trimmed.starts_with('\\')
            || trimmed.contains("..")
            || trimmed.contains('\\')
            || trimmed.contains('\0')
        {
            return Err(AdvancedMiddlewareError::PathConfinedViolation {
                target: trimmed.to_owned(),
                reason: "target escapes managed-skills confinement".to_owned(),
            });
        }
        if let Some((dir_part, file_part)) = trimmed.split_once('/') {
            if file_part != MANAGED_SKILL_FILENAME {
                return Err(AdvancedMiddlewareError::PathConfinedViolation {
                    target: trimmed.to_owned(),
                    reason: format!(
                        "only `<skill-name>/{MANAGED_SKILL_FILENAME}` Markdown files are allowed"
                    ),
                });
            }
            return ManagedSkillName::parse_normalized(dir_part);
        }
        ManagedSkillName::parse_normalized(trimmed)
    }

    /// Validate all create-skill preconditions and `R13` payload rules without writing to disk.
    pub(crate) fn validate_create_skill(
        &self,
        request: &CreateSkillRequest,
        now_unix_ms: u64,
    ) -> Result<(), AdvancedMiddlewareError> {
        let _mutation = self
            .mutation_lock
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_mutation"))?;
        let _ = self.prepare_create_unlocked(request, now_unix_ms)?;
        Ok(())
    }

    /// Validate all update-skill preconditions and `R13` payload rules without writing to disk.
    pub(crate) fn validate_update_skill(
        &self,
        request: &UpdateSkillRequest,
        now_unix_ms: u64,
    ) -> Result<(), AdvancedMiddlewareError> {
        let _mutation = self
            .mutation_lock
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_mutation"))?;
        let _ = self.prepare_update_unlocked(request, now_unix_ms)?;
        Ok(())
    }

    /// Atomically create a new confined managed skill (`<name>/SKILL.md`).
    pub fn create_skill(
        &self,
        request: &CreateSkillRequest,
        now_unix_ms: u64,
    ) -> Result<ManagedSkillRecord, AdvancedMiddlewareError> {
        let _mutation = self
            .mutation_lock
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_mutation"))?;

        let (rel_path, rendered) = self.prepare_create_unlocked(request, now_unix_ms)?;

        match self
            .safe_dir
            .write_file_atomic(&rel_path, rendered.as_bytes(), true, false)
        {
            Ok(()) => {}
            Err(FsSafeError::AlreadyExists { .. }) => {
                return Err(AdvancedMiddlewareError::SkillAlreadyExists {
                    name: request.name.as_str().to_owned(),
                });
            }
            Err(err) => return Err(err.into()),
        }

        let parsed = parse_skill_markdown(&rendered, &rel_path, self.config.max_skill_bytes)?;
        Ok(ManagedSkillRecord {
            name: parsed.name,
            description: parsed.description,
            relative_path: rel_path,
            byte_size: rendered.len(),
            provenance: parsed.provenance,
        })
    }

    /// Atomically update an existing confined managed skill while preserving provenance history.
    pub fn update_skill(
        &self,
        request: &UpdateSkillRequest,
        now_unix_ms: u64,
    ) -> Result<ManagedSkillRecord, AdvancedMiddlewareError> {
        let _mutation = self
            .mutation_lock
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_mutation"))?;

        let (rel_path, rendered) = self.prepare_update_unlocked(request, now_unix_ms)?;

        self.safe_dir
            .write_file_atomic(&rel_path, rendered.as_bytes(), false, true)?;

        let parsed = parse_skill_markdown(&rendered, &rel_path, self.config.max_skill_bytes)?;
        Ok(ManagedSkillRecord {
            name: parsed.name,
            description: parsed.description,
            relative_path: rel_path,
            byte_size: rendered.len(),
            provenance: parsed.provenance,
        })
    }

    fn prepare_create_unlocked(
        &self,
        request: &CreateSkillRequest,
        now_unix_ms: u64,
    ) -> Result<(String, String), AdvancedMiddlewareError> {
        {
            let authored = self
                .authored_skill_names
                .read()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_authored_names"))?;
            if authored.contains(request.name.as_str()) {
                return Err(AdvancedMiddlewareError::AuthoredSkillShadowed {
                    name: request.name.as_str().to_owned(),
                });
            }
        }

        let current_count = self.list_skills_unlocked()?.len();
        if current_count >= self.config.max_skills {
            return Err(AdvancedMiddlewareError::LimitExceeded {
                resource: "managed_skills",
                max: self.config.max_skills,
                actual: current_count.saturating_add(1),
            });
        }

        // Refuse symlinked skill directory before touching the child file.
        self.assert_skill_dir_not_symlink(&request.name)?;

        let rel_path = request.name.skill_file_rel_path();
        match self.safe_dir.stat_entry(&rel_path) {
            Ok(info) if info.kind == EntryKind::File => {
                return Err(AdvancedMiddlewareError::SkillAlreadyExists {
                    name: request.name.as_str().to_owned(),
                });
            }
            Ok(info) => {
                return Err(AdvancedMiddlewareError::PathConfinedViolation {
                    target: rel_path,
                    reason: format!(
                        "refusing to overwrite non-regular file entry ({:?})",
                        info.kind
                    ),
                });
            }
            Err(FsSafeError::NotFound { .. }) => {}
            Err(err) => return Err(err.into()),
        }

        let provenance = ManagedSkillProvenance::advance(true, None, &request.origin, now_unix_ms);
        let rendered = render_skill_markdown(
            &request.name,
            &request.description,
            &request.body,
            &provenance,
            self.config.max_skill_bytes,
        )?;
        Ok((rel_path, rendered))
    }

    fn prepare_update_unlocked(
        &self,
        request: &UpdateSkillRequest,
        now_unix_ms: u64,
    ) -> Result<(String, String), AdvancedMiddlewareError> {
        self.assert_skill_dir_not_symlink(&request.name)?;
        let rel_path = request.name.skill_file_rel_path();

        let stat = match self.safe_dir.stat_entry(&rel_path) {
            Ok(info) => info,
            Err(FsSafeError::NotFound { .. }) => {
                return Err(AdvancedMiddlewareError::SkillNotFound {
                    name: request.name.as_str().to_owned(),
                });
            }
            Err(err) => return Err(err.into()),
        };
        if stat.kind != EntryKind::File {
            return Err(AdvancedMiddlewareError::PathConfinedViolation {
                target: rel_path,
                reason: format!(
                    "refusing to overwrite non-regular file entry ({:?})",
                    stat.kind
                ),
            });
        }
        self.assert_file_not_executable(&rel_path, &request.name)?;

        let existing = self
            .safe_dir
            .read_file_bounded(&rel_path, self.config.max_skill_bytes)?;
        let prior_provenance = String::from_utf8(existing.bytes)
            .ok()
            .and_then(|text| {
                parse_skill_markdown(&text, &rel_path, self.config.max_skill_bytes).ok()
            })
            .and_then(|parsed| parsed.provenance);

        let provenance = ManagedSkillProvenance::advance(
            false,
            prior_provenance.as_ref(),
            &request.origin,
            now_unix_ms,
        );
        let rendered = render_skill_markdown(
            &request.name,
            &request.description,
            &request.body,
            &provenance,
            self.config.max_skill_bytes,
        )?;
        Ok((rel_path, rendered))
    }

    /// Read and re-validate a single confined managed skill from `managed-skills/`.
    pub fn read_skill(
        &self,
        name: &ManagedSkillName,
    ) -> Result<ManagedSkill, AdvancedMiddlewareError> {
        self.assert_skill_dir_not_symlink(name)?;
        let rel_path = name.skill_file_rel_path();
        let stat = match self.safe_dir.stat_entry(&rel_path) {
            Ok(info) => info,
            Err(FsSafeError::NotFound { .. }) => {
                return Err(AdvancedMiddlewareError::SkillNotFound {
                    name: name.as_str().to_owned(),
                });
            }
            Err(err) => return Err(err.into()),
        };
        if stat.kind != EntryKind::File {
            return Err(AdvancedMiddlewareError::PathConfinedViolation {
                target: rel_path,
                reason: format!(
                    "managed skill file must be a regular file (found {:?})",
                    stat.kind
                ),
            });
        }
        self.assert_file_not_executable(&rel_path, name)?;

        let read = self
            .safe_dir
            .read_file_bounded(&rel_path, self.config.max_skill_bytes)?;
        if read.truncated {
            return Err(AdvancedMiddlewareError::LimitExceeded {
                resource: "managed_skill_bytes",
                max: self.config.max_skill_bytes,
                actual: usize::try_from(read.total_size_bytes).unwrap_or(usize::MAX),
            });
        }
        let byte_size = read.bytes.len();
        let content = String::from_utf8(read.bytes).map_err(|_| {
            AdvancedMiddlewareError::ExecutablePayloadRejected {
                skill_name: name.as_str().to_owned(),
                reason: "SKILL.md contains non-UTF-8 binary data".to_owned(),
            }
        })?;
        let parsed = parse_skill_markdown(&content, &rel_path, self.config.max_skill_bytes)?;
        if parsed.name != *name {
            return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "SKILL.md frontmatter name `{}` does not match directory `{name}`",
                parsed.name
            )));
        }

        Ok(ManagedSkill {
            record: ManagedSkillRecord {
                name: parsed.name,
                description: parsed.description,
                relative_path: rel_path,
                byte_size,
                provenance: parsed.provenance,
            },
            body: parsed.body,
        })
    }

    /// List all valid confined managed skills inside `managed-skills/`, newest updated first.
    ///
    /// Symlinked directories, invalid directory names, symlinked `SKILL.md` entries, and files
    /// failing `R13` validation are never surfaced.
    pub fn list_skills(&self) -> Result<Vec<ManagedSkillRecord>, AdvancedMiddlewareError> {
        self.list_skills_unlocked()
    }

    /// Delete a confined managed skill (`<name>/SKILL.md`) strictly through [`SafeDir`],
    /// refusing symlinks fail-closed.
    pub fn delete_skill(&self, name: &ManagedSkillName) -> Result<(), AdvancedMiddlewareError> {
        let _mutation = self
            .mutation_lock
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_mutation"))?;
        self.delete_skill_unlocked(name)
    }

    /// Prune managed skills exceeding `policy.max_skills` or older than `policy.max_age_ms`.
    pub fn prune_skills(
        &self,
        policy: &PrunePolicy,
        now_unix_ms: u64,
    ) -> Result<PruneReport, AdvancedMiddlewareError> {
        let _mutation = self
            .mutation_lock
            .lock()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("autolearn_mutation"))?;

        let records = self.list_skills_unlocked()?;
        let mut kept = Vec::new();
        let mut pruned = Vec::new();

        for (rank_index, record) in records.into_iter().enumerate() {
            let too_old = match (policy.max_age_ms, record.provenance.as_ref()) {
                (Some(max_age), Some(prov)) => {
                    prov.updated_at_unix_ms.saturating_add(max_age) < now_unix_ms
                }
                _ => false,
            };
            let exceeds_count = policy.max_skills.is_some_and(|limit| rank_index >= limit);

            if too_old || exceeds_count {
                if !policy.dry_run {
                    self.delete_skill_unlocked(&record.name)?;
                }
                pruned.push(record.name);
            } else {
                kept.push(record.name);
            }
        }

        Ok(PruneReport {
            kept,
            pruned,
            dry_run: policy.dry_run,
        })
    }

    fn list_skills_unlocked(&self) -> Result<Vec<ManagedSkillRecord>, AdvancedMiddlewareError> {
        let max_scan = self.config.max_skills.saturating_mul(4).max(64);
        let entries = self.safe_dir.list_dir_bounded("", max_scan)?;
        let mut records = Vec::new();

        for entry in entries {
            if entry.kind != EntryKind::Directory {
                continue;
            }
            let Ok(skill_name) = ManagedSkillName::parse_strict(&entry.name) else {
                continue;
            };
            if let Ok(skill) = self.read_skill(&skill_name) {
                records.push(skill.record);
            }
        }

        records.sort_by(|left, right| {
            let left_ts = left
                .provenance
                .as_ref()
                .map_or(0, |prov| prov.updated_at_unix_ms);
            let right_ts = right
                .provenance
                .as_ref()
                .map_or(0, |prov| prov.updated_at_unix_ms);
            right_ts
                .cmp(&left_ts)
                .then_with(|| left.name.cmp(&right.name))
        });

        Ok(records)
    }

    fn delete_skill_unlocked(
        &self,
        name: &ManagedSkillName,
    ) -> Result<(), AdvancedMiddlewareError> {
        let dir_stat = match self.safe_dir.stat_entry(name.as_str()) {
            Ok(info) => info,
            Err(FsSafeError::NotFound { .. }) => {
                return Err(AdvancedMiddlewareError::SkillNotFound {
                    name: name.as_str().to_owned(),
                });
            }
            Err(err) => return Err(err.into()),
        };
        if dir_stat.kind == EntryKind::Symlink {
            return Err(AdvancedMiddlewareError::PathConfinedViolation {
                target: name.as_str().to_owned(),
                reason: "refusing to delete symlinked skill directory".to_owned(),
            });
        }
        if dir_stat.kind != EntryKind::Directory {
            return Err(AdvancedMiddlewareError::PathConfinedViolation {
                target: name.as_str().to_owned(),
                reason: format!("expected skill directory, found {:?}", dir_stat.kind),
            });
        }

        let rel_path = name.skill_file_rel_path();
        match self.safe_dir.remove_file(&rel_path) {
            Ok(()) => Ok(()),
            Err(FsSafeError::NotFound { .. }) => Err(AdvancedMiddlewareError::SkillNotFound {
                name: name.as_str().to_owned(),
            }),
            Err(err) => Err(err.into()),
        }
    }

    fn assert_skill_dir_not_symlink(
        &self,
        name: &ManagedSkillName,
    ) -> Result<(), AdvancedMiddlewareError> {
        match self.safe_dir.stat_entry(name.as_str()) {
            Ok(info) if info.kind == EntryKind::Symlink => {
                Err(AdvancedMiddlewareError::PathConfinedViolation {
                    target: name.as_str().to_owned(),
                    reason: "managed skill directory resolves through a symlink".to_owned(),
                })
            }
            Ok(info) if info.kind != EntryKind::Directory => {
                Err(AdvancedMiddlewareError::PathConfinedViolation {
                    target: name.as_str().to_owned(),
                    reason: format!(
                        "expected directory for skill `{name}`, found {:?}",
                        info.kind
                    ),
                })
            }
            Ok(_) | Err(FsSafeError::NotFound { .. }) => Ok(()),
            Err(err) => Err(err.into()),
        }
    }

    #[cfg(unix)]
    fn assert_file_not_executable(
        &self,
        rel_path: &str,
        name: &ManagedSkillName,
    ) -> Result<(), AdvancedMiddlewareError> {
        use std::os::unix::fs::PermissionsExt;

        let file = self.safe_dir.open_file_readonly(rel_path)?;
        let metadata = file.metadata().map_err(|err| {
            AdvancedMiddlewareError::FsSafe(format!("stat opened managed skill file: {err}"))
        })?;
        let mode = metadata.permissions().mode();
        if (mode & 0o111) != 0 {
            return Err(AdvancedMiddlewareError::ExecutablePayloadRejected {
                skill_name: name.as_str().to_owned(),
                reason: format!("SKILL.md has executable permission bits set (mode {mode:#o})"),
            });
        }
        Ok(())
    }

    #[cfg(not(unix))]
    fn assert_file_not_executable(
        &self,
        _rel_path: &str,
        _name: &ManagedSkillName,
    ) -> Result<(), AdvancedMiddlewareError> {
        Ok(())
    }
}

static INIT_MARKER_SEQ: AtomicU64 = AtomicU64::new(1);

fn ensure_no_symlink_ancestors(target: &Path) -> Result<(), AdvancedMiddlewareError> {
    if target.as_os_str().is_empty() {
        return Err(AdvancedMiddlewareError::PathConfinedViolation {
            target: String::new(),
            reason: "managed-skills directory path must not be empty".to_owned(),
        });
    }

    let mut prefix = PathBuf::new();
    for component in target.components() {
        match component {
            Component::ParentDir => {
                return Err(AdvancedMiddlewareError::PathConfinedViolation {
                    target: target.display().to_string(),
                    reason: "managed-skills directory path must not contain `..`".to_owned(),
                });
            }
            Component::CurDir => continue,
            Component::Prefix(_) | Component::RootDir => {
                prefix.push(component.as_os_str());
                continue;
            }
            Component::Normal(segment) => {
                prefix.push(segment);
            }
        }

        #[cfg(target_os = "macos")]
        if prefix == Path::new("/var") || prefix == Path::new("/tmp") || prefix == Path::new("/etc")
        {
            continue;
        }

        match std::fs::symlink_metadata(&prefix) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(AdvancedMiddlewareError::PathConfinedViolation {
                        target: prefix.display().to_string(),
                        reason: "managed-skills directory path traverses a symlink".to_owned(),
                    });
                }
                if !meta.is_dir() {
                    return Err(AdvancedMiddlewareError::PathConfinedViolation {
                        target: prefix.display().to_string(),
                        reason: "managed-skills ancestor component is not a directory".to_owned(),
                    });
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => break,
            Err(err) => {
                return Err(AdvancedMiddlewareError::FsSafe(format!(
                    "failed inspecting ancestor directory: {err}"
                )));
            }
        }
    }
    Ok(())
}

fn create_missing_dir_confined(target: &Path) -> Result<(), AdvancedMiddlewareError> {
    let mut existing_base = PathBuf::new();
    let mut missing: Vec<String> = Vec::new();
    let mut in_missing = false;

    for component in target.components() {
        match component {
            Component::ParentDir => {
                return Err(AdvancedMiddlewareError::PathConfinedViolation {
                    target: target.display().to_string(),
                    reason: "managed-skills directory path must not contain `..`".to_owned(),
                });
            }
            Component::CurDir => {}
            Component::Prefix(_) | Component::RootDir => {
                existing_base.push(component.as_os_str());
            }
            Component::Normal(segment) => {
                if !in_missing {
                    let candidate = existing_base.join(segment);
                    #[cfg(target_os = "macos")]
                    let is_macos_root_link = candidate == Path::new("/var")
                        || candidate == Path::new("/tmp")
                        || candidate == Path::new("/etc");
                    #[cfg(not(target_os = "macos"))]
                    let is_macos_root_link = false;

                    if is_macos_root_link {
                        existing_base = candidate;
                        continue;
                    }

                    match std::fs::symlink_metadata(&candidate) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() {
                                return Err(AdvancedMiddlewareError::PathConfinedViolation {
                                    target: candidate.display().to_string(),
                                    reason: "managed-skills directory path traverses a symlink"
                                        .to_owned(),
                                });
                            }
                            if !meta.is_dir() {
                                return Err(AdvancedMiddlewareError::PathConfinedViolation {
                                    target: candidate.display().to_string(),
                                    reason: "managed-skills ancestor component is not a directory"
                                        .to_owned(),
                                });
                            }
                            existing_base = candidate;
                            continue;
                        }
                        Err(err) if err.kind() == io::ErrorKind::NotFound => {
                            in_missing = true;
                        }
                        Err(err) => {
                            return Err(AdvancedMiddlewareError::FsSafe(format!(
                                "failed inspecting ancestor directory: {err}"
                            )));
                        }
                    }
                }

                let name = segment.to_str().ok_or_else(|| {
                    AdvancedMiddlewareError::PathConfinedViolation {
                        target: target.display().to_string(),
                        reason: "managed-skills directory component must be valid UTF-8".to_owned(),
                    }
                })?;
                if is_reserved_metadata_component(name) {
                    return Err(AdvancedMiddlewareError::PathConfinedViolation {
                        target: target.display().to_string(),
                        reason: format!(
                            "refusing to auto-create reserved metadata directory `{name}`"
                        ),
                    });
                }
                missing.push(name.to_owned());
            }
        }
    }

    if missing.is_empty() {
        return Ok(());
    }

    let base_path = if existing_base.as_os_str().is_empty() {
        Path::new(".")
    } else {
        existing_base.as_path()
    };
    let base_safe = SafeDir::open(base_path)?;
    let seq = INIT_MARKER_SEQ.fetch_add(1, Ordering::Relaxed);
    let marker = format!(".autolearn_dir_init_{}_{seq}", std::process::id());
    let rel_marker = format!("{}/{marker}", missing.join("/"));
    base_safe.write_file_atomic(&rel_marker, b"", true, false)?;
    match base_safe.remove_file(&rel_marker) {
        Ok(()) | Err(FsSafeError::NotFound { .. }) => Ok(()),
        Err(err) => Err(err.into()),
    }
}
