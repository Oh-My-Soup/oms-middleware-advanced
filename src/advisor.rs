//! Second-model turn review middleware (`advisor`), `WATCHDOG.yml` loader, emission guard,
//! and [`AdviseTool`] (`oms_sdk::Tool`).

#![cfg(feature = "advisor")]

mod commands;
mod config;
mod guard;
mod middleware;
mod tool;
mod types;

pub use self::{
    commands::{
        AdvisorBudgetConfig, AdvisorCliOverride, AdvisorCommand, AdvisorCommandOutcome,
        AdvisorMiddlewareStateSnapshot, AdvisorReviewer, AdvisorTurnReviewBatch, AdvisorVerdict,
        AdvisorVerdictKind, DEFAULT_MAX_ADVISOR_INVOCATIONS_PER_RUN,
        DEFAULT_MAX_ADVISOR_INVOCATIONS_PER_SESSION, ReviewSkipReason, ReviewerOutput,
        TurnReviewContext, parse_advisor_cli_flag, parse_advisor_slash_command,
    },
    config::{
        MAX_ADVISOR_INVOCATIONS_LIMIT, MAX_ADVISORS_IN_WATCHDOG, MAX_WATCHDOG_YAML_BYTES,
        WatchdogConfig,
    },
    guard::{
        ADVISOR_DEFAULT_BUDGET_PER_UPDATE, ADVISOR_DEFAULT_HISTORY_CAPACITY,
        ADVISOR_MAX_BUDGET_PER_UPDATE, AdvisorAdmission, AdvisorEmissionGuard,
        AdvisorSuppressionReason, normalize_advisor_note,
    },
    middleware::AdvisorMiddleware,
    tool::{
        ADVISE_TOOL_ID, AdviseDetails, AdviseInput, AdviseTool, AdvisorDeliveryChannel,
        AdvisorNote, AdvisorNoteSink, AdvisorSeverity, DeliveryRoutingContext,
        MAX_ADVISOR_DELIVERED_NOTES, PrimaryTurnState, compare_advisor_notes,
        format_advisor_batch_content, is_interrupt_immune_turn_active,
        resolve_advisor_delivery_channel,
    },
    types::{
        ADVISOR_DEFAULT_TOOLS, AdvisorReviewMode, AdvisorRuntimeStatus, AdvisorSessionScope,
        AdvisorSlug, AdvisorSpec, AdvisorSyncBacklog, slugify_advisor_name,
    },
};
