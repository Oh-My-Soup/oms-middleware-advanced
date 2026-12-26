//! [`AdvisorMiddleware`] (`oms_sdk::Middleware`) orchestrating bounded second-model turn reviews
//! via `WATCHDOG.yml`.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, MiddlewareProposal, ModuleIdentity,
    PromptContribution, PromptRegion, SchedulingClass, SessionId, ToolDescriptor, ToolInvocation,
    TrustClass,
};
use oms_sdk::{Middleware, SdkError};

use crate::{
    advisor::{
        commands::{
            AdvisorBudgetConfig, AdvisorCliOverride, AdvisorCommand, AdvisorCommandOutcome,
            AdvisorMiddlewareStateSnapshot, AdvisorReviewer, AdvisorTurnReviewBatch,
            AdvisorVerdict, AdvisorVerdictKind, ReviewSkipReason, TurnReviewContext,
        },
        config::{MAX_ADVISOR_INVOCATIONS_LIMIT, WatchdogConfig},
        guard::{ADVISOR_DEFAULT_HISTORY_CAPACITY, AdvisorEmissionGuard},
        tool::{AdvisorNote, AdvisorSeverity, compare_advisor_notes, format_advisor_batch_content},
        types::{
            AdvisorReviewMode, AdvisorRuntimeStatus, AdvisorSessionScope, AdvisorSlug, AdvisorSpec,
        },
    },
    error::AdvancedMiddlewareError,
    redaction::redact_sensitive_text,
    tool_class::{classify_tool_invocation, default_tool_classes, effective_descriptor_class},
};

/// Maximum pending advisory notes buffered for `contribute_prompt` (`CS-37`).
const MAX_PENDING_ADVISORY_NOTES: usize = 64;

#[derive(Debug)]
struct PerAdvisorRuntime {
    status: AdvisorRuntimeStatus,
    guard: AdvisorEmissionGuard,
    invocations_used: usize,
    eligible_turns_seen: u64,
}

#[derive(Debug)]
struct AdvisorMiddlewareState {
    enabled: bool,
    watchdog: WatchdogConfig,
    budget: AdvisorBudgetConfig,
    session_invocations_used: usize,
    run_invocations_used: usize,
    per_advisor: BTreeMap<AdvisorSlug, PerAdvisorRuntime>,
    pending_notes: Vec<AdvisorNote>,
    active_blockers: Vec<AdvisorNote>,
    tool_classes: BTreeMap<String, SchedulingClass>,
}

/// Slot 5 [`Middleware`] orchestrating bounded second-model turn reviews via `WATCHDOG.yml`.
pub struct AdvisorMiddleware {
    middleware_id: String,
    module_identity: ModuleIdentity,
    reviewer: Option<Arc<dyn AdvisorReviewer>>,
    state: RwLock<AdvisorMiddlewareState>,
}

impl fmt::Debug for AdvisorMiddleware {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AdvisorMiddleware")
            .field("middleware_id", &self.middleware_id)
            .field("has_reviewer", &self.reviewer.is_some())
            .finish_non_exhaustive()
    }
}

impl AdvisorMiddleware {
    /// Construct an [`AdvisorMiddleware`] from a validated [`WatchdogConfig`] and
    /// [`AdvisorBudgetConfig`].
    pub fn new(
        module_identity: ModuleIdentity,
        watchdog: WatchdogConfig,
        budget: AdvisorBudgetConfig,
        enabled: bool,
    ) -> Result<Self, AdvancedMiddlewareError> {
        budget.validate()?;
        let mut effective_budget = budget;
        if let Some(yaml_max_inv) = watchdog.max_invocations {
            effective_budget.max_invocations_per_session = effective_budget
                .max_invocations_per_session
                .min(yaml_max_inv);
        }
        let per_advisor = build_per_advisor_runtimes(&watchdog, &effective_budget);
        Ok(Self {
            middleware_id: "oms/middleware-advanced/advisor".to_owned(),
            module_identity,
            reviewer: None,
            state: RwLock::new(AdvisorMiddlewareState {
                enabled,
                watchdog,
                budget: effective_budget,
                session_invocations_used: 0,
                run_invocations_used: 0,
                per_advisor,
                pending_notes: Vec::new(),
                active_blockers: Vec::new(),
                tool_classes: default_tool_classes(),
            }),
        })
    }

    /// Attach the pluggable second-model [`AdvisorReviewer`] backend.
    pub fn with_reviewer(mut self, reviewer: Arc<dyn AdvisorReviewer>) -> Self {
        self.reviewer = Some(reviewer);
        self
    }

    /// Register a tool descriptor's effective [`SchedulingClass`] for blocker mutation gating.
    pub fn register_tool_descriptor(
        &self,
        descriptor: &ToolDescriptor,
    ) -> Result<(), AdvancedMiddlewareError> {
        let class = effective_descriptor_class(descriptor);
        let mut state = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("advisor_middleware"))?;
        state.tool_classes.insert(descriptor.tool_id.clone(), class);
        Ok(())
    }

    /// Apply a parsed [`AdvisorCliOverride`] (`--advisor` flag).
    pub fn apply_cli_override(
        &self,
        cli_override: AdvisorCliOverride,
    ) -> Result<(), AdvancedMiddlewareError> {
        let mut state = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("advisor_middleware"))?;
        match cli_override {
            AdvisorCliOverride::Enable => state.enabled = true,
            AdvisorCliOverride::Disable => state.enabled = false,
            AdvisorCliOverride::SetBudget(limit) => {
                if limit == 0 || limit > MAX_ADVISOR_INVOCATIONS_LIMIT {
                    return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                        "advisor invocation budget must be in 1..={MAX_ADVISOR_INVOCATIONS_LIMIT}"
                    )));
                }
                state.budget.max_invocations_per_session = limit;
            }
            AdvisorCliOverride::EnableWithModel(model_selector) => {
                state.enabled = true;
                if state.watchdog.advisors.is_empty() {
                    let mut default_advisor = AdvisorSpec::new("default-advisor")?;
                    default_advisor.model = Some(model_selector);
                    state.watchdog.advisors.push(default_advisor);
                } else {
                    for advisor in &mut state.watchdog.advisors {
                        advisor.model = Some(model_selector.clone());
                    }
                }
                state.per_advisor = build_per_advisor_runtimes(&state.watchdog, &state.budget);
            }
        }
        Ok(())
    }

    /// Apply a parsed [`AdvisorCommand`] (`/advisor ...`).
    pub fn apply_command(
        &self,
        command: AdvisorCommand,
    ) -> Result<AdvisorCommandOutcome, AdvancedMiddlewareError> {
        let mut state = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("advisor_middleware"))?;

        let message = match command {
            AdvisorCommand::Status => format!(
                "Advisor is {} ({}/{} session invocations used, {} active blockers).",
                if state.enabled { "enabled" } else { "disabled" },
                state.session_invocations_used,
                state.budget.max_invocations_per_session,
                state.active_blockers.len()
            ),
            AdvisorCommand::Enable => {
                state.enabled = true;
                "Advisor enabled.".to_owned()
            }
            AdvisorCommand::Disable => {
                state.enabled = false;
                "Advisor disabled.".to_owned()
            }
            AdvisorCommand::Pause { slug } => {
                let Some(entry) = state.per_advisor.get_mut(&slug) else {
                    return Err(AdvancedMiddlewareError::InvalidCommand(format!(
                        "unknown advisor `{slug}`"
                    )));
                };
                entry.status = AdvisorRuntimeStatus::Paused;
                if let Some(spec) = state
                    .watchdog
                    .advisors
                    .iter_mut()
                    .find(|advisor| advisor.slug == slug)
                {
                    spec.enabled = false;
                }
                format!("Paused advisor `{slug}`.")
            }
            AdvisorCommand::Resume { slug } => {
                let Some(entry) = state.per_advisor.get_mut(&slug) else {
                    return Err(AdvancedMiddlewareError::InvalidCommand(format!(
                        "unknown advisor `{slug}`"
                    )));
                };
                entry.status = AdvisorRuntimeStatus::Running;
                if let Some(spec) = state
                    .watchdog
                    .advisors
                    .iter_mut()
                    .find(|advisor| advisor.slug == slug)
                {
                    spec.enabled = true;
                }
                format!("Resumed advisor `{slug}`.")
            }
            AdvisorCommand::SetBudget { max_invocations } => {
                if max_invocations == 0 || max_invocations > MAX_ADVISOR_INVOCATIONS_LIMIT {
                    return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                        "advisor invocation budget must be in 1..={MAX_ADVISOR_INVOCATIONS_LIMIT}"
                    )));
                }
                state.budget.max_invocations_per_session = max_invocations;
                format!("Advisor session invocation budget set to {max_invocations}.")
            }
            AdvisorCommand::AcknowledgeBlockers => {
                let cleared = state.active_blockers.len();
                state.active_blockers.clear();
                format!("Acknowledged and cleared {cleared} active advisor blocker(s).")
            }
            AdvisorCommand::Reset => {
                state.session_invocations_used = 0;
                state.run_invocations_used = 0;
                state.pending_notes.clear();
                state.active_blockers.clear();
                for runtime in state.per_advisor.values_mut() {
                    runtime.guard.reset();
                    runtime.invocations_used = 0;
                    runtime.eligible_turns_seen = 0;
                    if runtime.status == AdvisorRuntimeStatus::Error
                        || runtime.status == AdvisorRuntimeStatus::QuotaExhausted
                    {
                        runtime.status = AdvisorRuntimeStatus::Running;
                    }
                }
                "Advisor session state, dedupe history, and invocation counters reset.".to_owned()
            }
        };

        let snapshot = snapshot_locked(&state);
        Ok(AdvisorCommandOutcome { message, snapshot })
    }

    /// Reset only the per-run invocation counter when a new user run begins.
    pub fn begin_run(&self) -> Result<(), AdvancedMiddlewareError> {
        let mut state = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("advisor_middleware"))?;
        state.run_invocations_used = 0;
        Ok(())
    }

    /// Inspect a snapshot of the middleware state.
    pub fn snapshot(&self) -> Result<AdvisorMiddlewareStateSnapshot, AdvancedMiddlewareError> {
        let state = self
            .state
            .read()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("advisor_middleware"))?;
        Ok(snapshot_locked(&state))
    }

    /// Drain buffered advisory notes rendered for the primary agent.
    pub fn drain_pending_notes(&self) -> Result<Vec<AdvisorNote>, AdvancedMiddlewareError> {
        let mut state = self
            .state
            .write()
            .map_err(|_| AdvancedMiddlewareError::LockPoisoned("advisor_middleware"))?;
        let mut notes = std::mem::take(&mut state.pending_notes);
        notes.sort_by(compare_advisor_notes);
        Ok(notes)
    }

    /// Execute a bounded turn-review pass across all eligible advisors in the roster.
    ///
    /// Releases internal locks before awaiting the pluggable [`AdvisorReviewer`], enforces strict
    /// session/run/per-advisor invocation budgets fail-closed, filters all returned notes through
    /// each advisor's [`AdvisorEmissionGuard`], and emits structured [`AdvisorVerdict`]s.
    pub async fn review_turn(
        &self,
        mut context: TurnReviewContext,
    ) -> Result<AdvisorTurnReviewBatch, AdvancedMiddlewareError> {
        let mut batch = AdvisorTurnReviewBatch::default();

        let (candidates, shared_instructions) = {
            let mut state = self
                .state
                .write()
                .map_err(|_| AdvancedMiddlewareError::LockPoisoned("advisor_middleware"))?;

            if !state.enabled {
                batch.skipped.push(ReviewSkipReason::MiddlewareDisabled);
                return Ok(batch);
            }

            let mut eligible = Vec::new();
            let shared_instr = state.watchdog.instructions.clone();
            let advisors_snapshot = state.watchdog.advisors.clone();

            for advisor in advisors_snapshot {
                let status = state
                    .per_advisor
                    .get(&advisor.slug)
                    .map_or(AdvisorRuntimeStatus::Paused, |rt| rt.status);
                if !advisor.enabled || status != AdvisorRuntimeStatus::Running {
                    batch
                        .skipped
                        .push(ReviewSkipReason::AdvisorDisabledOrPaused {
                            advisor_slug: advisor.slug,
                        });
                    continue;
                }
                if !scope_matches(advisor.scope, context.is_subagent) {
                    batch.skipped.push(ReviewSkipReason::ScopeMismatch {
                        advisor_slug: advisor.slug,
                    });
                    continue;
                }
                if !cadence_matches(advisor.review_mode, context.is_agent_end) {
                    batch.skipped.push(ReviewSkipReason::CadenceNotEligible {
                        advisor_slug: advisor.slug,
                    });
                    continue;
                }

                let interval_hit = match state.per_advisor.get_mut(&advisor.slug) {
                    Some(runtime) => {
                        runtime.eligible_turns_seen = runtime.eligible_turns_seen.saturating_add(1);
                        let interval = u64::from(advisor.review_interval.max(1));
                        runtime.eligible_turns_seen % interval == 0
                    }
                    None => false,
                };
                if !interval_hit {
                    batch.skipped.push(ReviewSkipReason::CadenceNotEligible {
                        advisor_slug: advisor.slug,
                    });
                    continue;
                }

                eligible.push(advisor);
            }

            (eligible, shared_instr)
        };

        if candidates.is_empty() {
            return Ok(batch);
        }

        let Some(reviewer) = self.reviewer.as_ref().map(Arc::clone) else {
            return Err(AdvancedMiddlewareError::backend_failed(
                "advisor",
                "no AdvisorReviewer backend is configured",
            ));
        };

        if context.shared_instructions.is_none() {
            context.shared_instructions = shared_instructions;
        }

        for advisor in candidates {
            // Reserve invocation budget atomically BEFORE awaiting the reviewer so concurrent
            // callers cannot bypass the budget ceiling.
            let reservation = {
                let mut state = self
                    .state
                    .write()
                    .map_err(|_| AdvancedMiddlewareError::LockPoisoned("advisor_middleware"))?;

                if state.session_invocations_used >= state.budget.max_invocations_per_session {
                    Err(ReviewSkipReason::BudgetExhausted {
                        scope: "session".to_owned(),
                        limit: state.budget.max_invocations_per_session,
                    })
                } else if state.run_invocations_used >= state.budget.max_invocations_per_run {
                    Err(ReviewSkipReason::BudgetExhausted {
                        scope: "run".to_owned(),
                        limit: state.budget.max_invocations_per_run,
                    })
                } else if let Some(per_advisor_cap) = advisor.max_invocations {
                    let used = state
                        .per_advisor
                        .get(&advisor.slug)
                        .map_or(0, |rt| rt.invocations_used);
                    if used >= per_advisor_cap {
                        Err(ReviewSkipReason::BudgetExhausted {
                            scope: format!("advisor:{}", advisor.slug),
                            limit: per_advisor_cap,
                        })
                    } else {
                        commit_invocation_reservation(&mut state, &advisor.slug)?
                    }
                } else {
                    commit_invocation_reservation(&mut state, &advisor.slug)?
                }
            };

            let (invocations_used, invocations_remaining) = match reservation {
                Ok(counts) => counts,
                Err(skip_reason) => {
                    batch.skipped.push(skip_reason);
                    continue;
                }
            };

            let mut per_advisor_ctx = context.clone();
            if !advisor.include_reasoning {
                per_advisor_ctx.reasoning_excerpt = None;
            }

            let review_result = reviewer.review_turn(&advisor, &per_advisor_ctx).await;

            let reviewer_output = match review_result {
                Ok(output) => output,
                Err(err) => {
                    let mut state = self
                        .state
                        .write()
                        .map_err(|_| AdvancedMiddlewareError::LockPoisoned("advisor_middleware"))?;
                    if let Some(rt) = state.per_advisor.get_mut(&advisor.slug) {
                        rt.status = AdvisorRuntimeStatus::Error;
                    }
                    return Err(err);
                }
            };

            let verdict = {
                let mut state = self
                    .state
                    .write()
                    .map_err(|_| AdvancedMiddlewareError::LockPoisoned("advisor_middleware"))?;
                let mut admitted = Vec::new();
                let mut suppressed_count = 0usize;

                if let Some(runtime) = state.per_advisor.get_mut(&advisor.slug) {
                    runtime.guard.begin_update();
                    for mut candidate in reviewer_output.notes {
                        candidate.note = redact_sensitive_text(&candidate.note);
                        let decision =
                            runtime
                                .guard
                                .admit(&candidate.note, candidate.severity.rank(), false);
                        if decision.accepted {
                            candidate.advisor = Some(advisor.slug.as_str().to_owned());
                            candidate.turn = Some(context.turn_number);
                            admitted.push(candidate);
                        } else {
                            suppressed_count = suppressed_count.saturating_add(1);
                        }
                    }
                }

                let verdict_kind = derive_verdict_kind(reviewer_output.approved, &admitted);
                for note in &admitted {
                    if state.pending_notes.len() < MAX_PENDING_ADVISORY_NOTES {
                        state.pending_notes.push(note.clone());
                    }
                    if note.severity == AdvisorSeverity::Blocker
                        && state.active_blockers.len() < MAX_PENDING_ADVISORY_NOTES
                    {
                        state.active_blockers.push(note.clone());
                    }
                }

                AdvisorVerdict {
                    advisor_slug: advisor.slug.clone(),
                    verdict: verdict_kind,
                    summary: redact_sensitive_text(&reviewer_output.summary),
                    notes: admitted,
                    suppressed_count,
                    review_turn: context.turn_number,
                    invocations_used,
                    invocations_remaining,
                }
            };

            if verdict.verdict == AdvisorVerdictKind::Block {
                batch.has_blocker = true;
            }
            batch.verdicts.push(verdict);
        }

        Ok(batch)
    }
}

#[async_trait]
impl Middleware for AdvisorMiddleware {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        let state = self
            .state
            .read()
            .map_err(|_| SdkError::Internal("advisor middleware lock poisoned".to_owned()))?;
        if !state.enabled
            || !state.budget.gate_mutations_on_blocker
            || state.active_blockers.is_empty()
        {
            return Ok(MiddlewareProposal::AllowUnchanged);
        }

        let class = classify_tool_invocation(&state.tool_classes, invocation);
        if matches!(class, SchedulingClass::Write | SchedulingClass::Exec) {
            let lead_note = state
                .active_blockers
                .last()
                .map_or("active advisor blocker", |entry| entry.note.as_str());
            return Ok(MiddlewareProposal::DenyEffect {
                reason: format!(
                    "Advisor blocker active; resolve or acknowledge before running {:?} tool `{}`: {}",
                    class,
                    redact_sensitive_text(&invocation.tool_id),
                    redact_sensitive_text(lead_note)
                ),
                hard_denial: false,
            });
        }
        Ok(MiddlewareProposal::AllowUnchanged)
    }

    async fn contribute_prompt(
        &self,
        _session_id: SessionId,
        _branch_id: BranchId,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let notes = {
            let state = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("advisor middleware lock poisoned".to_owned()))?;
            if !state.enabled || state.pending_notes.is_empty() {
                return Ok(Vec::new());
            }
            let mut copy = state.pending_notes.clone();
            copy.sort_by(compare_advisor_notes);
            copy
        };

        let rendered = format_advisor_batch_content(&notes, None);
        let digest = ContentDigest::sha256_of(rendered.as_bytes());
        let short_hex = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
        let blob = BlobRef::new(format!("blob:advisor:notes:{short_hex}"))?;
        let cost = u64::try_from(rendered.len())
            .unwrap_or(u64::MAX)
            .div_ceil(4)
            .saturating_add(4);

        Ok(vec![PromptContribution {
            module_identity: self.module_identity.clone(),
            contribution_id: format!("advisor-notes-{short_hex}"),
            placement: PromptRegion::VolatileTail,
            trust_class: TrustClass::TrustedStatic,
            priority: 85,
            scope: scope.clone(),
            content_ref: blob,
            estimated_cost: cost,
            provenance: "advisor_middleware:review_notes".to_owned(),
        }])
    }
}

fn build_per_advisor_runtimes(
    watchdog: &WatchdogConfig,
    budget: &AdvisorBudgetConfig,
) -> BTreeMap<AdvisorSlug, PerAdvisorRuntime> {
    let mut runtimes = BTreeMap::new();
    for spec in &watchdog.advisors {
        let per_update = spec
            .max_notes_per_update
            .or(watchdog.max_notes_per_update)
            .unwrap_or(budget.default_max_notes_per_update);
        let status = if spec.enabled {
            AdvisorRuntimeStatus::Running
        } else {
            AdvisorRuntimeStatus::Paused
        };
        runtimes.insert(
            spec.slug.clone(),
            PerAdvisorRuntime {
                status,
                guard: AdvisorEmissionGuard::new(ADVISOR_DEFAULT_HISTORY_CAPACITY, per_update),
                invocations_used: 0,
                eligible_turns_seen: 0,
            },
        );
    }
    runtimes
}

fn commit_invocation_reservation(
    state: &mut AdvisorMiddlewareState,
    slug: &AdvisorSlug,
) -> Result<Result<(usize, usize), ReviewSkipReason>, AdvancedMiddlewareError> {
    let next_session = state.session_invocations_used.checked_add(1).ok_or(
        AdvancedMiddlewareError::BudgetExhausted {
            scope: "session".to_owned(),
            limit: state.budget.max_invocations_per_session,
        },
    )?;
    let next_run = state.run_invocations_used.checked_add(1).ok_or(
        AdvancedMiddlewareError::BudgetExhausted {
            scope: "run".to_owned(),
            limit: state.budget.max_invocations_per_run,
        },
    )?;

    state.session_invocations_used = next_session;
    state.run_invocations_used = next_run;
    if let Some(rt) = state.per_advisor.get_mut(slug) {
        rt.invocations_used = rt.invocations_used.saturating_add(1);
    }

    let remaining = state
        .budget
        .max_invocations_per_session
        .saturating_sub(state.session_invocations_used);
    Ok(Ok((state.session_invocations_used, remaining)))
}

const fn scope_matches(scope: AdvisorSessionScope, is_subagent: bool) -> bool {
    match scope {
        AdvisorSessionScope::All => true,
        AdvisorSessionScope::Main => !is_subagent,
        AdvisorSessionScope::Subagent => is_subagent,
    }
}

const fn cadence_matches(mode: AdvisorReviewMode, is_agent_end: bool) -> bool {
    match mode {
        AdvisorReviewMode::Turn => true,
        AdvisorReviewMode::AgentEnd => is_agent_end,
    }
}

fn derive_verdict_kind(approved: bool, admitted_notes: &[AdvisorNote]) -> AdvisorVerdictKind {
    if admitted_notes
        .iter()
        .any(|note| note.severity == AdvisorSeverity::Blocker)
    {
        AdvisorVerdictKind::Block
    } else if admitted_notes
        .iter()
        .any(|note| note.severity == AdvisorSeverity::Concern)
    {
        AdvisorVerdictKind::RequestChanges
    } else if !admitted_notes.is_empty() {
        AdvisorVerdictKind::Advise
    } else if approved {
        AdvisorVerdictKind::Approve
    } else {
        AdvisorVerdictKind::RequestChanges
    }
}

fn snapshot_locked(state: &AdvisorMiddlewareState) -> AdvisorMiddlewareStateSnapshot {
    let advisor_statuses = state
        .per_advisor
        .iter()
        .map(|(slug, runtime)| (slug.clone(), runtime.status))
        .collect();
    AdvisorMiddlewareStateSnapshot {
        enabled: state.enabled,
        session_invocations_used: state.session_invocations_used,
        session_invocation_limit: state.budget.max_invocations_per_session,
        run_invocations_used: state.run_invocations_used,
        run_invocation_limit: state.budget.max_invocations_per_run,
        active_blockers: state.active_blockers.len(),
        pending_notes: state.pending_notes.len(),
        advisor_statuses,
    }
}
