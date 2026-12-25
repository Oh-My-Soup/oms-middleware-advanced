//! Typed errors for `oms-middleware-advanced` (RFC-0001 §4.4 Slot 5, RFC-0002).
//!
//! All error messages are redacted against accidental secret leakage (`CS-54`, `R19`).

#[cfg(any(feature = "advisor", feature = "autolearn"))]
use oms_platform_fs_safe::FsSafeError;
use thiserror::Error;

use crate::redaction::redact_sensitive_text;

/// Unified error type returned across `auto_thinking`, `advisor`, `autolearn`, and `vibe`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AdvancedMiddlewareError {
    /// Caller supplied an invalid configuration constraint or parameter.
    #[error("invalid middleware constraint: {0}")]
    InvalidConstraint(String),

    /// A typed identifier failed validation (`CS-27`, `CS-82`).
    #[error("invalid identifier for `{field}`: {reason}")]
    InvalidIdentifier { field: &'static str, reason: String },

    /// An explicit bounded resource limit was exceeded (`CS-37`).
    #[error("resource limit exceeded for `{resource}`: actual {actual} exceeds max {max}")]
    LimitExceeded {
        resource: &'static str,
        max: usize,
        actual: usize,
    },

    /// A bounded invocation or emission budget was exhausted.
    #[error("budget exhausted for `{scope}` (limit {limit})")]
    BudgetExhausted { scope: String, limit: usize },

    /// Failed to parse or validate a YAML document (`WATCHDOG.yml` or `SKILL.md` frontmatter).
    #[error("YAML parse error in `{source_name}`{}: {reason}", format_line(*.line))]
    YamlParseError {
        source_name: String,
        line: Option<usize>,
        reason: String,
    },

    /// A pluggable backend (LLM classifier, advisor reviewer, lesson store, or worker mesh) failed.
    #[error("backend `{subsystem}` failed: {reason}")]
    BackendFailed {
        subsystem: &'static str,
        reason: String,
    },

    /// A path or symlink escaped or violated a confined directory boundary (`R13`, `CS-85`).
    #[error("confined path violation for `{target}`: {reason}")]
    PathConfinedViolation { target: String, reason: String },

    /// A learned skill payload was rejected under `R13` executable/active-payload rules.
    #[error("executable payload rejected in managed skill `{skill_name}`: {reason}")]
    ExecutablePayloadRejected { skill_name: String, reason: String },

    /// Attempted to create a managed skill that already exists.
    #[error("managed skill `{name}` already exists")]
    SkillAlreadyExists { name: String },

    /// Attempted to read, update, or delete a managed skill that does not exist.
    #[error("managed skill `{name}` does not exist")]
    SkillNotFound { name: String },

    /// Attempted to create a managed skill whose name is already claimed by a user-authored skill.
    #[error("managed skill `{name}` is shadowed by an authored skill")]
    AuthoredSkillShadowed { name: String },

    /// The read-only Vibe director attempted a mutating or exec tool directly.
    #[error("vibe director read-only violation for tool `{tool_id}`: {reason}")]
    DirectorReadOnlyViolation { tool_id: String, reason: String },

    /// Referenced Vibe worker session does not exist.
    #[error("vibe worker `{worker_id}` was not found")]
    WorkerNotFound { worker_id: String },

    /// Attempted to spawn more concurrent Vibe workers than the configured limit.
    #[error("vibe worker limit exceeded (max {max_workers})")]
    WorkerLimitExceeded { max_workers: usize },

    /// Attempted an illegal operation against a Vibe worker in its current lifecycle state.
    #[error("invalid action `{action}` for vibe worker `{worker_id}` in state `{state}`")]
    InvalidWorkerState {
        worker_id: String,
        state: String,
        action: String,
    },

    /// Failed to parse or execute a slash command or CLI override (`/advisor`, `--advisor`, `/vibe`).
    #[error("invalid command: {0}")]
    InvalidCommand(String),

    /// Underlying confined filesystem operation failed.
    #[error("confined filesystem error: {0}")]
    FsSafe(String),

    /// Internal synchronization primitive was poisoned.
    #[error("internal lock poisoned in `{0}`")]
    LockPoisoned(&'static str),
}

impl AdvancedMiddlewareError {
    /// Construct a redacted [`Self::BackendFailed`] error.
    pub fn backend_failed(subsystem: &'static str, reason: impl AsRef<str>) -> Self {
        Self::BackendFailed {
            subsystem,
            reason: redact_sensitive_text(reason.as_ref()),
        }
    }

    /// Construct a redacted [`Self::InvalidConstraint`] error.
    pub fn invalid_constraint(reason: impl AsRef<str>) -> Self {
        Self::InvalidConstraint(redact_sensitive_text(reason.as_ref()))
    }
}

#[cfg(any(feature = "advisor", feature = "autolearn"))]
impl From<FsSafeError> for AdvancedMiddlewareError {
    fn from(error: FsSafeError) -> Self {
        match error {
            FsSafeError::SymlinkBlocked { path } => Self::PathConfinedViolation {
                target: redact_sensitive_text(&path),
                reason: "symlinks are hard-blocked inside confined directories".to_owned(),
            },
            FsSafeError::PathEscape { path } => Self::PathConfinedViolation {
                target: redact_sensitive_text(&path),
                reason: "path escapes confined directory root".to_owned(),
            },
            FsSafeError::ReservedMetadataPath { path } => Self::PathConfinedViolation {
                target: redact_sensitive_text(&path),
                reason: "reserved metadata paths are forbidden".to_owned(),
            },
            FsSafeError::InvalidPath { path, reason } => Self::PathConfinedViolation {
                target: redact_sensitive_text(&path),
                reason: redact_sensitive_text(&reason),
            },
            other => Self::FsSafe(redact_sensitive_text(&other.to_string())),
        }
    }
}

fn format_line(line: Option<usize>) -> String {
    match line {
        Some(line_no) => format!(" at line {line_no}"),
        None => String::new(),
    }
}

#[cfg(all(test, any(feature = "advisor", feature = "autolearn")))]
mod tests {
    use super::*;
    use crate::redaction::REDACTED_PLACEHOLDER;

    #[test]
    fn fs_safe_error_conversion_redacts_sensitive_paths_and_reasons() {
        let cases = [
            (
                FsSafeError::SymlinkBlocked {
                    path: "skills/Authorization: Bearer symlink-secret-token/SKILL.md".to_owned(),
                },
                "symlink-secret-token",
            ),
            (
                FsSafeError::PathEscape {
                    path: "../sk-proj-escapeSecretValue12345/SKILL.md".to_owned(),
                },
                "sk-proj-escapeSecretValue12345",
            ),
            (
                FsSafeError::ReservedMetadataPath {
                    path: ".git/api_key=reserved-secret-value".to_owned(),
                },
                "reserved-secret-value",
            ),
            (
                FsSafeError::InvalidPath {
                    path: "bad/ghp_invalidPathSecret123456".to_owned(),
                    reason: "rejected Authorization: Bearer invalid-reason-secret".to_owned(),
                },
                "ghp_invalidPathSecret123456",
            ),
        ];

        for (fs_err, leaked_secret) in cases {
            let converted = AdvancedMiddlewareError::from(fs_err);
            let rendered = converted.to_string();
            assert!(
                !rendered.contains(leaked_secret),
                "leaked `{leaked_secret}` in `{rendered}`"
            );
            assert!(
                rendered.contains(REDACTED_PLACEHOLDER),
                "missing redaction placeholder in `{rendered}`"
            );
            let AdvancedMiddlewareError::PathConfinedViolation { target, reason } = converted
            else {
                panic!("expected PathConfinedViolation");
            };
            assert!(!target.contains(leaked_secret));
            assert!(target.contains(REDACTED_PLACEHOLDER));
            assert!(!reason.contains("invalid-reason-secret"));
        }

        let other_err = AdvancedMiddlewareError::from(FsSafeError::NotFound {
            path: "missing/Authorization: Bearer notfound-secret".to_owned(),
        });
        let other_rendered = other_err.to_string();
        assert!(!other_rendered.contains("notfound-secret"));
        assert!(other_rendered.contains(REDACTED_PLACEHOLDER));
    }
}
