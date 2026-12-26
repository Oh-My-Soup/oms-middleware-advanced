//! [`oms_sdk::Middleware`] implementation for [`VibeDirector`]: enforces strict read-only tool
//! gating in Vibe/Plan/Prewalk modes and injects the Vibe director system prompt contribution.

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, MiddlewareProposal,
    PromptContribution, PromptRegion, SchedulingClass, SessionId, ToolInvocation, TrustClass,
};
use oms_sdk::{Middleware, SdkError};

use crate::{
    redaction::redact_sensitive_text,
    tool_class::{capability_grants_direct_mutation_or_exec, classify_tool_invocation},
    vibe::{director::VibeDirector, mode::AgentMode, tools::VIBE_DIRECTOR_TOOL_IDS},
};

#[async_trait]
impl Middleware for VibeDirector {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        let (mode, class) = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("vibe director lock poisoned".to_owned()))?;
            let class = classify_tool_invocation(&guard.tool_classes, invocation);
            (guard.mode, class)
        };

        match mode {
            AgentMode::Vibe => {
                // Canonical Vibe orchestration tools are allowed on the director ONLY when they
                // carry no direct workspace-mutation, process-spawn, network, or secret grants.
                if VIBE_DIRECTOR_TOOL_IDS.contains(&invocation.tool_id.as_str()) {
                    let has_forbidden_cap = invocation
                        .granted_capabilities
                        .iter()
                        .any(capability_grants_direct_mutation_or_exec);
                    if has_forbidden_cap {
                        return Ok(MiddlewareProposal::DenyEffect {
                            reason: format!(
                                "Vibe director denies `{}` carrying direct write/exec/network/secret capability grants",
                                redact_sensitive_text(&invocation.tool_id)
                            ),
                            hard_denial: true,
                        });
                    }
                    return Ok(MiddlewareProposal::AllowUnchanged);
                }

                match class {
                    SchedulingClass::Read => Ok(MiddlewareProposal::AllowUnchanged),
                    SchedulingClass::Write | SchedulingClass::Exec => {
                        Ok(MiddlewareProposal::DenyEffect {
                            reason: format!(
                                "Vibe mode director is strictly read-only and denies {:?} tool `{}`; delegate file mutations or commands to a persistent worker via `vibe_assign`",
                                class,
                                redact_sensitive_text(&invocation.tool_id)
                            ),
                            hard_denial: true,
                        })
                    }
                }
            }
            AgentMode::Plan | AgentMode::Prewalk => match class {
                SchedulingClass::Read => Ok(MiddlewareProposal::AllowUnchanged),
                SchedulingClass::Write | SchedulingClass::Exec => {
                    Ok(MiddlewareProposal::DenyEffect {
                        reason: format!(
                            "{mode} mode denies {:?} tool `{}` (read-only mode)",
                            class,
                            redact_sensitive_text(&invocation.tool_id)
                        ),
                        hard_denial: true,
                    })
                }
            },
            AgentMode::Normal | AgentMode::Goal => Ok(MiddlewareProposal::AllowUnchanged),
        }
    }

    async fn contribute_prompt(
        &self,
        _session_id: SessionId,
        _branch_id: BranchId,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let mode = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("vibe director lock poisoned".to_owned()))?;
            guard.mode
        };
        if mode != AgentMode::Vibe {
            return Ok(Vec::new());
        }

        let text = "Active mode: VIBE DIRECTOR. You are strictly read-only: inspect code and architecture using read-only tools, delegate every file edit or shell execution to persistent worker sessions via `vibe_assign`, monitor progress with `vibe_status`, and evaluate deliverables with `vibe_review`.";
        let digest = ContentDigest::sha256_of(text.as_bytes());
        let short_hex = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
        let blob = BlobRef::new(format!("blob:vibe:director:{short_hex}"))?;
        let cost = u64::try_from(text.len())
            .unwrap_or(u64::MAX)
            .div_ceil(4)
            .saturating_add(4);

        Ok(vec![PromptContribution {
            module_identity: self.module_identity.clone(),
            contribution_id: format!("vibe-director-{short_hex}"),
            placement: PromptRegion::SystemInstructions,
            trust_class: TrustClass::TrustedStatic,
            priority: 100,
            scope: scope.clone(),
            content_ref: blob,
            estimated_cost: cost,
            provenance: "vibe_director:read_only_mode".to_owned(),
        }])
    }
}
