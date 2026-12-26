//! Advisor review DTOs, [`AdvisorReviewer`] trait, bounded budget config, and `/advisor` /
//! `--advisor` command & CLI flag parsers.

use std::{collections::BTreeMap, fmt};

use async_trait::async_trait;
use oms_contracts::{BranchId, SessionId};
use serde::{Deserialize, Serialize};

use crate::{
    advisor::{
        config::MAX_ADVISOR_INVOCATIONS_LIMIT,
        guard::{ADVISOR_DEFAULT_BUDGET_PER_UPDATE, ADVISOR_MAX_BUDGET_PER_UPDATE},
        tool::{AdvisorNote, AdvisorSeverity},
        types::{AdvisorRuntimeStatus, AdvisorSlug, AdvisorSpec},
    },
    error::AdvancedMiddlewareError,
    redaction::redact_sensitive_text,
};

/// Default bounded advisor review invocation ceiling per session.
pub const DEFAULT_MAX_ADVISOR_INVOCATIONS_PER_SESSION: usize = 32;

/// Default bounded advisor review invocation ceiling per single run.
pub const DEFAULT_MAX_ADVISOR_INVOCATIONS_PER_RUN: usize = 8;

/// Structured approval/critique verdict emitted by an advisor review cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdvisorVerdictKind {
    /// No blocking or concerning issues detected; work is approved to continue.
    Approve,
    /// Minor non-blocking suggestions (`Nit` notes only).
    Advise,
    /// Substantive concerns raised (`Concern` notes present).
    RequestChanges,
    /// Critical defect or safety issue (`Blocker` note present).
    Block,
}

/// Complete verdict emitted after evaluating one advisor against a primary turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisorVerdict {
    /// Slug of the advisor that produced this verdict.
    pub advisor_slug: AdvisorSlug,
    /// High-level approval/critique disposition.
    pub verdict: AdvisorVerdictKind,
    /// Concise redacted summary of the review outcome.
    pub summary: String,
    /// Admitted notes passing the emission guard.
    pub notes: Vec<AdvisorNote>,
    /// Number of candidate notes dropped by the emission guard (empty, noise, duplicate, rate-limit).
    pub suppressed_count: usize,
    /// Primary turn number reviewed.
    pub review_turn: u64,
    /// Cumulative advisor review invocations consumed after this review.
    pub invocations_used: usize,
    /// Remaining advisor review invocations in the active session budget.
    pub invocations_remaining: usize,
}

/// Reason an advisor review was skipped without invoking the reviewer model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum ReviewSkipReason {
    MiddlewareDisabled,
    AdvisorDisabledOrPaused { advisor_slug: AdvisorSlug },
    CadenceNotEligible { advisor_slug: AdvisorSlug },
    ScopeMismatch { advisor_slug: AdvisorSlug },
    BudgetExhausted { scope: String, limit: usize },
}

/// Aggregated result of running [`crate::advisor::AdvisorMiddleware::review_turn`] across the
/// active roster.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisorTurnReviewBatch {
    /// Verdicts produced by advisors that executed this turn.
    pub verdicts: Vec<AdvisorVerdict>,
    /// Reasons individual advisors (or the entire batch) were skipped.
    pub skipped: Vec<ReviewSkipReason>,
    /// Whether any verdict in this batch was [`AdvisorVerdictKind::Block`].
    pub has_blocker: bool,
}

/// Context supplied to an [`AdvisorReviewer`] for evaluating one primary turn.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnReviewContext {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    /// Monotonic 1-indexed primary turn counter.
    pub turn_number: u64,
    /// `true` when this hook fires at a terminal agent yield (`agent-end`).
    pub is_agent_end: bool,
    /// `true` when reviewing a subagent session rather than the primary top-level session.
    pub is_subagent: bool,
    /// Concise summary or transcript excerpt of the primary turn.
    pub turn_summary: String,
    /// Optional primary reasoning excerpt (forwarded only when `advisor.include_reasoning`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_excerpt: Option<String>,
    /// Tool names invoked during this turn.
    #[serde(default)]
    pub tools_invoked: Vec<String>,
    /// Shared baseline instructions from `WATCHDOG.yml`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_instructions: Option<String>,
}

impl fmt::Debug for TurnReviewContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TurnReviewContext")
            .field("session_id", &self.session_id)
            .field("branch_id", &self.branch_id)
            .field("turn_number", &self.turn_number)
            .field("is_agent_end", &self.is_agent_end)
            .field("is_subagent", &self.is_subagent)
            .field("turn_summary_bytes", &self.turn_summary.len())
            .field("has_reasoning", &self.reasoning_excerpt.is_some())
            .field("tools_invoked", &self.tools_invoked)
            .field(
                "has_shared_instructions",
                &self.shared_instructions.is_some(),
            )
            .finish()
    }
}

/// Raw critique/approval output returned by a pluggable [`AdvisorReviewer`] before emission-guard
/// filtering.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewerOutput {
    /// Explicit approval flag when no actionable concerns were found.
    pub approved: bool,
    /// Summary of the review.
    pub summary: String,
    /// Candidate advice notes to filter through [`crate::advisor::AdvisorEmissionGuard`].
    #[serde(default)]
    pub notes: Vec<AdvisorNote>,
}

/// Pluggable second-model turn reviewer backend consumed by [`crate::advisor::AdvisorMiddleware`].
#[async_trait]
pub trait AdvisorReviewer: Send + Sync {
    /// Review a single primary turn under the given [`AdvisorSpec`].
    async fn review_turn(
        &self,
        advisor: &AdvisorSpec,
        context: &TurnReviewContext,
    ) -> Result<ReviewerOutput, AdvancedMiddlewareError>;
}

/// Bounded budget and enforcement knobs for [`crate::advisor::AdvisorMiddleware`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisorBudgetConfig {
    /// Maximum total advisor invocations allowed across the session (`1..=1024`).
    pub max_invocations_per_session: usize,
    /// Maximum advisor invocations allowed within a single run (`1..=1024`).
    pub max_invocations_per_run: usize,
    /// Default non-blocker notes per update when `WATCHDOG.yml` leaves it unset (`1..=32`).
    pub default_max_notes_per_update: usize,
    /// If `true`, an unacknowledged `Blocker` verdict denies `Write`/`Exec` tool invocations via
    /// `before_tool_authorize` until acknowledged or reset.
    pub gate_mutations_on_blocker: bool,
    /// Minimum severity required to continue an idle primary run.
    pub continue_severity: AdvisorSeverity,
    /// Post-interrupt cooldown turns during which non-blockers downgrade to asides.
    pub immune_turns: u64,
}

impl Default for AdvisorBudgetConfig {
    fn default() -> Self {
        Self {
            max_invocations_per_session: DEFAULT_MAX_ADVISOR_INVOCATIONS_PER_SESSION,
            max_invocations_per_run: DEFAULT_MAX_ADVISOR_INVOCATIONS_PER_RUN,
            default_max_notes_per_update: ADVISOR_DEFAULT_BUDGET_PER_UPDATE,
            gate_mutations_on_blocker: true,
            continue_severity: AdvisorSeverity::Concern,
            immune_turns: 3,
        }
    }
}

impl AdvisorBudgetConfig {
    /// Validate budget limits fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), AdvancedMiddlewareError> {
        if self.max_invocations_per_session == 0
            || self.max_invocations_per_session > MAX_ADVISOR_INVOCATIONS_LIMIT
        {
            return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "max_invocations_per_session must be in 1..={MAX_ADVISOR_INVOCATIONS_LIMIT}"
            )));
        }
        if self.max_invocations_per_run == 0
            || self.max_invocations_per_run > MAX_ADVISOR_INVOCATIONS_LIMIT
        {
            return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "max_invocations_per_run must be in 1..={MAX_ADVISOR_INVOCATIONS_LIMIT}"
            )));
        }
        if self.default_max_notes_per_update == 0
            || self.default_max_notes_per_update > ADVISOR_MAX_BUDGET_PER_UPDATE
        {
            return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "default_max_notes_per_update must be in 1..={ADVISOR_MAX_BUDGET_PER_UPDATE}"
            )));
        }
        Ok(())
    }
}

/// Parsed `--advisor` CLI flag override.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AdvisorCliOverride {
    /// `--advisor` or `--advisor=on`
    Enable,
    /// `--advisor=off`
    Disable,
    /// `--advisor=budget:<n>`
    SetBudget(usize),
    /// `--advisor=<model_selector>` (enables advisor with an explicit model override)
    EnableWithModel(String),
}

/// Parse a `--advisor` CLI flag value (`--advisor`, `--advisor=on|off`, `--advisor=budget:<n>`,
/// or `--advisor=<model_selector>`).
pub fn parse_advisor_cli_flag(raw: &str) -> Result<AdvisorCliOverride, AdvancedMiddlewareError> {
    let trimmed = raw.trim();
    if trimmed == "--advisor" || trimmed == "--advisor=on" || trimmed == "--advisor=true" {
        return Ok(AdvisorCliOverride::Enable);
    }
    if trimmed == "--advisor=off" || trimmed == "--advisor=false" {
        return Ok(AdvisorCliOverride::Disable);
    }
    let Some(value) = trimmed.strip_prefix("--advisor=") else {
        return Err(AdvancedMiddlewareError::InvalidCommand(format!(
            "unrecognized advisor CLI flag `{}`",
            redact_sensitive_text(trimmed)
        )));
    };
    let value = value.trim();
    if value.is_empty() {
        return Err(AdvancedMiddlewareError::InvalidCommand(
            "`--advisor=` requires a value".to_owned(),
        ));
    }
    if let Some(budget_str) = value.strip_prefix("budget:") {
        let budget = budget_str.trim().parse::<usize>().map_err(|_| {
            AdvancedMiddlewareError::InvalidCommand(
                "`--advisor=budget:<n>` requires a positive integer".to_owned(),
            )
        })?;
        if budget == 0 || budget > MAX_ADVISOR_INVOCATIONS_LIMIT {
            return Err(AdvancedMiddlewareError::InvalidCommand(format!(
                "advisor budget must be in 1..={MAX_ADVISOR_INVOCATIONS_LIMIT}"
            )));
        }
        return Ok(AdvisorCliOverride::SetBudget(budget));
    }
    Ok(AdvisorCliOverride::EnableWithModel(value.to_owned()))
}

/// Parsed `/advisor` slash command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum AdvisorCommand {
    Status,
    Enable,
    Disable,
    Pause { slug: AdvisorSlug },
    Resume { slug: AdvisorSlug },
    SetBudget { max_invocations: usize },
    AcknowledgeBlockers,
    Reset,
}

/// Parse a `/advisor ...` interactive slash command.
pub fn parse_advisor_slash_command(raw: &str) -> Result<AdvisorCommand, AdvancedMiddlewareError> {
    let trimmed = raw.trim();
    let Some(rest) = trimmed.strip_prefix("/advisor") else {
        return Err(AdvancedMiddlewareError::InvalidCommand(
            "advisor slash command must start with `/advisor`".to_owned(),
        ));
    };
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return Err(AdvancedMiddlewareError::InvalidCommand(
            "advisor slash command must start with `/advisor` followed by whitespace or end of input"
                .to_owned(),
        ));
    }
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    match tokens.as_slice() {
        [] | ["status"] => Ok(AdvisorCommand::Status),
        ["on" | "enable"] => Ok(AdvisorCommand::Enable),
        ["off" | "disable"] => Ok(AdvisorCommand::Disable),
        ["reset"] => Ok(AdvisorCommand::Reset),
        ["ack" | "acknowledge"] => Ok(AdvisorCommand::AcknowledgeBlockers),
        ["pause", raw_slug] => Ok(AdvisorCommand::Pause {
            slug: AdvisorSlug::new(*raw_slug)?,
        }),
        ["resume", raw_slug] => Ok(AdvisorCommand::Resume {
            slug: AdvisorSlug::new(*raw_slug)?,
        }),
        ["budget", raw_num] => {
            let max_invocations = raw_num.parse::<usize>().map_err(|_| {
                AdvancedMiddlewareError::InvalidCommand(
                    "`/advisor budget <n>` requires a positive integer".to_owned(),
                )
            })?;
            if max_invocations == 0 || max_invocations > MAX_ADVISOR_INVOCATIONS_LIMIT {
                return Err(AdvancedMiddlewareError::InvalidCommand(format!(
                    "advisor budget must be in 1..={MAX_ADVISOR_INVOCATIONS_LIMIT}"
                )));
            }
            Ok(AdvisorCommand::SetBudget { max_invocations })
        }
        _ => Err(AdvancedMiddlewareError::InvalidCommand(format!(
            "unsupported `/advisor` arguments: `{}`",
            redact_sensitive_text(rest.trim())
        ))),
    }
}

/// Snapshot of [`crate::advisor::AdvisorMiddleware`] runtime state for status displays and command
/// responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisorMiddlewareStateSnapshot {
    pub enabled: bool,
    pub session_invocations_used: usize,
    pub session_invocation_limit: usize,
    pub run_invocations_used: usize,
    pub run_invocation_limit: usize,
    pub active_blockers: usize,
    pub pending_notes: usize,
    pub advisor_statuses: BTreeMap<AdvisorSlug, AdvisorRuntimeStatus>,
}

/// Outcome returned by [`crate::advisor::AdvisorMiddleware::apply_command`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisorCommandOutcome {
    pub message: String,
    pub snapshot: AdvisorMiddlewareStateSnapshot,
}
