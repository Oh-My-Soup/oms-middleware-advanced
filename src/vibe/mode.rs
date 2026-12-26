//! [`AgentMode`] (including [`AgentMode::Vibe`]), [`VibeCliFlavor`], and `/vibe` slash command
//! parsing.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{
    error::AdvancedMiddlewareError,
    redaction::redact_sensitive_text,
    vibe::worker::{WorkerReviewVerdict, WorkerSessionId},
};

/// Extended agent execution mode including [`AgentMode::Vibe`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    /// Standard interactive execution mode.
    #[default]
    Normal,
    /// Read-only planning mode.
    Plan,
    /// Autonomous goal execution mode.
    Goal,
    /// Pre-execution read-only reconnaissance mode.
    Prewalk,
    /// Read-only director mode delegating mutations to persistent worker sessions.
    Vibe,
}

impl AgentMode {
    /// Canonical wire/CLI identifier for this mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Plan => "plan",
            Self::Goal => "goal",
            Self::Prewalk => "prewalk",
            Self::Vibe => "vibe",
        }
    }

    /// Returns `true` for modes that restrict the primary agent from direct workspace mutations.
    pub const fn is_read_only(self) -> bool {
        matches!(self, Self::Plan | Self::Prewalk | Self::Vibe)
    }
}

impl fmt::Display for AgentMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for AgentMode {
    type Err = AdvancedMiddlewareError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "normal" => Ok(Self::Normal),
            "plan" => Ok(Self::Plan),
            "goal" => Ok(Self::Goal),
            "prewalk" => Ok(Self::Prewalk),
            "vibe" => Ok(Self::Vibe),
            other => Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "unknown agent mode `{}`",
                redact_sensitive_text(other)
            ))),
        }
    }
}

/// Worker model-tier flavor orchestrated by [`crate::vibe::VibeDirector`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VibeCliFlavor {
    /// Low-latency worker preset for targeted mechanical edits (`sonic` role).
    #[default]
    Fast,
    /// High-capability worker preset for complex multi-file implementation (`task` role).
    Good,
}

impl VibeCliFlavor {
    /// Canonical string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Good => "good",
        }
    }

    /// Bundled OMS agent role name corresponding to this flavor (`vibe/runtime.ts` parity).
    pub const fn bundled_agent_role(self) -> &'static str {
        match self {
            Self::Fast => "sonic",
            Self::Good => "task",
        }
    }
}

impl FromStr for VibeCliFlavor {
    type Err = AdvancedMiddlewareError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast" => Ok(Self::Fast),
            "good" => Ok(Self::Good),
            other => Err(AdvancedMiddlewareError::InvalidCommand(format!(
                "unknown vibe worker flavor `{}` (expected `fast` or `good`)",
                redact_sensitive_text(other)
            ))),
        }
    }
}

/// Parsed `/vibe` interactive slash command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum VibeCommand {
    /// `/vibe` or `/vibe on` — enter [`AgentMode::Vibe`].
    Enter,
    /// `/vibe off` or `/vibe exit` — terminate live workers and leave [`AgentMode::Vibe`].
    Exit,
    /// `/vibe status [worker_id]` — display active worker statuses.
    Status {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        worker_id: Option<WorkerSessionId>,
    },
    /// `/vibe assign [--flavor fast|good] <worker_id> <task...>` — assign or continue a worker.
    Assign {
        worker_id: WorkerSessionId,
        flavor: VibeCliFlavor,
        task: String,
    },
    /// `/vibe review <worker_id> <approve|changes|reject> [feedback...]` — record a review verdict.
    Review {
        worker_id: WorkerSessionId,
        verdict: WorkerReviewVerdict,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        feedback: Option<String>,
    },
    /// `/vibe kill <worker_id>` — terminate a worker session.
    Kill { worker_id: WorkerSessionId },
}

/// Parse a `/vibe ...` slash command string.
pub fn parse_vibe_command(raw: &str) -> Result<VibeCommand, AdvancedMiddlewareError> {
    let trimmed = raw.trim();
    let Some(rest) = trimmed.strip_prefix("/vibe") else {
        return Err(AdvancedMiddlewareError::InvalidCommand(
            "vibe command must start with `/vibe`".to_owned(),
        ));
    };
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return Err(AdvancedMiddlewareError::InvalidCommand(
            "vibe command must start with `/vibe` followed by whitespace or end of input"
                .to_owned(),
        ));
    }
    let rest = rest.trim();
    if rest.is_empty() || rest == "on" || rest == "enter" {
        return Ok(VibeCommand::Enter);
    }
    if rest == "off" || rest == "exit" {
        return Ok(VibeCommand::Exit);
    }

    let mut parts = rest.splitn(2, char::is_whitespace);
    let verb = parts.next().unwrap_or("");
    let tail = parts.next().unwrap_or("").trim();

    match verb {
        "status" | "list" => {
            if tail.is_empty() {
                Ok(VibeCommand::Status { worker_id: None })
            } else {
                Ok(VibeCommand::Status {
                    worker_id: Some(WorkerSessionId::new(tail)?),
                })
            }
        }
        "kill" => {
            if tail.is_empty() {
                return Err(AdvancedMiddlewareError::InvalidCommand(
                    "`/vibe kill <worker_id>` requires a worker id".to_owned(),
                ));
            }
            Ok(VibeCommand::Kill {
                worker_id: WorkerSessionId::new(tail)?,
            })
        }
        "assign" => parse_assign_tail(tail),
        "review" => parse_review_tail(tail),
        _ => Err(AdvancedMiddlewareError::InvalidCommand(format!(
            "unsupported `/vibe` subcommand `{}`",
            redact_sensitive_text(verb)
        ))),
    }
}

fn parse_assign_tail(tail: &str) -> Result<VibeCommand, AdvancedMiddlewareError> {
    let mut cursor = tail.trim();
    let mut flavor = VibeCliFlavor::Fast;

    if let Some(after_flag) = cursor.strip_prefix("--flavor") {
        let after_sep = if let Some(after_eq) = after_flag.strip_prefix('=') {
            after_eq
        } else if after_flag.starts_with(char::is_whitespace) {
            after_flag.trim_start()
        } else {
            return Err(AdvancedMiddlewareError::InvalidCommand(
                "`--flavor` must be followed by `=` or whitespace (e.g. `--flavor fast` or `--flavor=good`)"
                    .to_owned(),
            ));
        };
        let mut split = after_sep.splitn(2, char::is_whitespace);
        let flavor_token = split.next().unwrap_or("");
        flavor = VibeCliFlavor::from_str(flavor_token)?;
        cursor = split.next().unwrap_or("").trim();
    }

    let mut split = cursor.splitn(2, char::is_whitespace);
    let raw_worker = split.next().unwrap_or("").trim();
    let task = split.next().unwrap_or("").trim();
    if raw_worker.is_empty() || task.is_empty() {
        return Err(AdvancedMiddlewareError::InvalidCommand(
            "`/vibe assign [--flavor fast|good] <worker_id> <task>` requires worker id and task"
                .to_owned(),
        ));
    }

    Ok(VibeCommand::Assign {
        worker_id: WorkerSessionId::new(raw_worker)?,
        flavor,
        task: task.to_owned(),
    })
}

fn parse_review_tail(tail: &str) -> Result<VibeCommand, AdvancedMiddlewareError> {
    let mut first = tail.splitn(2, char::is_whitespace);
    let raw_worker = first.next().unwrap_or("").trim();
    let after_worker = first.next().unwrap_or("").trim();
    if raw_worker.is_empty() || after_worker.is_empty() {
        return Err(AdvancedMiddlewareError::InvalidCommand(
            "`/vibe review <worker_id> <approve|changes|reject> [feedback]` requires worker id and verdict"
                .to_owned(),
        ));
    }

    let mut second = after_worker.splitn(2, char::is_whitespace);
    let raw_verdict = second.next().unwrap_or("").trim();
    let raw_feedback = second.next().unwrap_or("").trim();
    let verdict = WorkerReviewVerdict::from_str(raw_verdict)?;
    let feedback = (!raw_feedback.is_empty()).then(|| raw_feedback.to_owned());

    Ok(VibeCommand::Review {
        worker_id: WorkerSessionId::new(raw_worker)?,
        verdict,
        feedback,
    })
}
