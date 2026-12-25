//! [`AutoThinkingClassifier`] and pluggable [`LlmEffortClassifier`] backend.

use std::{fmt, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{EffortPolicy, ThinkingEffort};
use serde::{Deserialize, Serialize};

use crate::{
    auto_thinking::rules::{
        ComplexitySignals, clamp_effort_to_supported, extract_complexity_signals,
        map_score_to_effort,
    },
    error::AdvancedMiddlewareError,
    redaction::redact_sensitive_text,
};

/// Maximum UTF-8 bytes scanned from prompt or `solution_space` text (`CS-37`).
pub const MAX_PROMPT_SCAN_BYTES: usize = 64 * 1024;

/// Maximum distinct referenced file paths counted per turn (`CS-37`).
pub const MAX_REFERENCED_FILES: usize = 512;

/// Score cutoffs mapping offline complexity scores to `Low` / `Medium` / `High` / `Max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComplexityThresholds {
    /// Minimum score required to escalate from `Low` to `Medium`.
    pub medium_score: u32,
    /// Minimum score required to escalate from `Medium` to `High`.
    pub high_score: u32,
    /// Minimum score required to escalate from `High` to `Max`.
    pub max_score: u32,
}

impl Default for ComplexityThresholds {
    fn default() -> Self {
        Self {
            medium_score: 22,
            high_score: 54,
            max_score: 105,
        }
    }
}

impl ComplexityThresholds {
    /// Validate strictly increasing non-zero thresholds (`0 < medium < high < max`).
    pub fn validate(self) -> Result<(), AdvancedMiddlewareError> {
        if self.medium_score == 0
            || self.medium_score >= self.high_score
            || self.high_score >= self.max_score
        {
            return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "auto_thinking thresholds must satisfy 0 < medium ({}) < high ({}) < max ({})",
                self.medium_score, self.high_score, self.max_score
            )));
        }
        Ok(())
    }
}

/// Configuration governing [`AutoThinkingClassifier`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoThinkingConfig {
    /// Minimum effort floor emitted by `EffortPolicy::Auto` (defaults to `ThinkingEffort::Low`).
    pub min_auto_effort: ThinkingEffort,
    /// Maximum effort ceiling emitted by `EffortPolicy::Auto` unless `explicit_ultrathink` is set
    /// (defaults to `ThinkingEffort::Max`).
    pub max_auto_effort: ThinkingEffort,
    /// Fallback effort used when a model has no controllable effort surface or `Inherit` has no
    /// parent effort.
    pub default_fallback_effort: ThinkingEffort,
    /// Whether a pluggable LLM backend error falls back cleanly to deterministic offline rules.
    /// Set to `false` to fail closed on backend error.
    pub fallback_to_offline_on_llm_error: bool,
    /// Score cutoffs for offline rule classification.
    pub thresholds: ComplexityThresholds,
}

impl Default for AutoThinkingConfig {
    fn default() -> Self {
        Self {
            min_auto_effort: ThinkingEffort::Low,
            max_auto_effort: ThinkingEffort::Max,
            default_fallback_effort: ThinkingEffort::Medium,
            fallback_to_offline_on_llm_error: true,
            thresholds: ComplexityThresholds::default(),
        }
    }
}

impl AutoThinkingConfig {
    /// Validate configuration invariants fail-closed.
    pub fn validate(&self) -> Result<(), AdvancedMiddlewareError> {
        self.thresholds.validate()?;
        if self.min_auto_effort > self.max_auto_effort {
            return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "min_auto_effort ({}) cannot exceed max_auto_effort ({})",
                self.min_auto_effort, self.max_auto_effort
            )));
        }
        Ok(())
    }
}

/// Prompt and turn signals evaluated by [`AutoThinkingClassifier`].
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnComplexityInput {
    /// User prompt or turn instruction text.
    pub prompt: String,
    /// Optional delegator `solutionSpace` description; when non-blank, takes precedence as text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solution_space: Option<String>,
    /// Explicit code context byte count (in addition to fenced blocks in `prompt`).
    #[serde(default)]
    pub code_bytes: usize,
    /// Explicit code context line count (in addition to fenced blocks in `prompt`).
    #[serde(default)]
    pub code_lines: usize,
    /// File paths explicitly referenced by the turn.
    #[serde(default)]
    pub referenced_files: Vec<String>,
    /// Optional caller-supplied multi-file scope hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_file_count: Option<usize>,
    /// Number of consecutive or recent tool failure retries on this turn/run.
    #[serde(default)]
    pub tool_failure_retries: u32,
    /// Prior turns elapsed in the active session.
    #[serde(default)]
    pub prior_turn_count: u32,
    /// Explicit user `ultrathink` cue lifting the auto ceiling to [`ThinkingEffort::Max`].
    #[serde(default)]
    pub explicit_ultrathink: bool,
}

impl TurnComplexityInput {
    /// Convenience constructor for a plain prompt string.
    pub fn from_prompt(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            ..Self::default()
        }
    }
}

impl fmt::Debug for TurnComplexityInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TurnComplexityInput")
            .field("prompt_bytes", &self.prompt.len())
            .field("has_solution_space", &self.solution_space.is_some())
            .field("code_bytes", &self.code_bytes)
            .field("code_lines", &self.code_lines)
            .field("referenced_files_len", &self.referenced_files.len())
            .field("estimated_file_count", &self.estimated_file_count)
            .field("tool_failure_retries", &self.tool_failure_retries)
            .field("prior_turn_count", &self.prior_turn_count)
            .field("explicit_ultrathink", &self.explicit_ultrathink)
            .finish()
    }
}

/// Coarser 3-bucket difficulty classification used by small local on-device judge models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalDifficultyBucket {
    /// Simple request -> [`ThinkingEffort::Low`].
    Trivial,
    /// Substantive request -> [`ThinkingEffort::High`].
    Moderate,
    /// Open-ended hard request -> [`ThinkingEffort::Xhigh`].
    Hard,
}

impl LocalDifficultyBucket {
    /// Map the 3-class local bucket to a concrete [`ThinkingEffort`].
    pub const fn to_effort(self) -> ThinkingEffort {
        match self {
            Self::Trivial => ThinkingEffort::Low,
            Self::Moderate => ThinkingEffort::High,
            Self::Hard => ThinkingEffort::Xhigh,
        }
    }
}

/// Request delivered to a pluggable [`LlmEffortClassifier`] backend.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmClassificationRequest {
    /// Bounded prompt or `solution_space` text for the judge model.
    pub input_text: String,
    /// `true` when `input_text` came from `solution_space`.
    pub is_solution_space: bool,
    /// Eligible concrete [`ThinkingEffort`] levels the target model can use under the active cap.
    pub allowed_efforts: Vec<ThinkingEffort>,
    /// Pre-extracted offline complexity signals supplied as structured hints.
    pub signals: ComplexitySignals,
}

impl fmt::Debug for LlmClassificationRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LlmClassificationRequest")
            .field("input_bytes", &self.input_text.len())
            .field("is_solution_space", &self.is_solution_space)
            .field("allowed_efforts", &self.allowed_efforts)
            .field("signals", &self.signals)
            .finish()
    }
}

/// Structured response returned by a pluggable [`LlmEffortClassifier`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmClassificationResponse {
    /// Selected concrete effort level.
    pub effort: ThinkingEffort,
    /// Optional terse rationale (redacted before storage/logging).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
}

impl LlmClassificationResponse {
    /// Construct a response from a 3-class local difficulty bucket.
    pub fn from_local_bucket(bucket: LocalDifficultyBucket, rationale: impl Into<String>) -> Self {
        Self {
            effort: bucket.to_effort(),
            rationale: Some(rationale.into()),
        }
    }
}

/// Optional pluggable LLM classifier used by [`AutoThinkingClassifier`] when multiple effort tiers
/// are eligible.
#[async_trait]
pub trait LlmEffortClassifier: Send + Sync {
    /// Stable identifier of the classifier backend (for telemetry and audit trails).
    fn backend_id(&self) -> &str;

    /// Returns `true` when this backend runs a small local 3-bucket model (`Trivial`/`Moderate`/`Hard`)
    /// capped at [`ThinkingEffort::Xhigh`].
    fn is_local_bucket_model(&self) -> bool {
        false
    }

    /// Classify the turn complexity into one of `request.allowed_efforts`.
    async fn classify(
        &self,
        request: &LlmClassificationRequest,
    ) -> Result<LlmClassificationResponse, AdvancedMiddlewareError>;
}

/// Provenance explaining how an [`EffortDecision`] was reached.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ClassificationSource {
    /// Resolved directly from `EffortPolicy::Persistent` or `EffortPolicy::Inherit`.
    ExplicitPolicy,
    /// Short-circuited without invoking a classifier because at most one eligible tier existed.
    SingleSupportedTier,
    /// Classified deterministically by offline complexity scoring rules.
    OfflineRules,
    /// Classified by the configured pluggable LLM backend.
    LlmClassifier { backend_id: String },
    /// Fell back cleanly to deterministic offline rules after a pluggable LLM backend error.
    OfflineFallbackAfterBackendError { backend_id: String },
}

/// Concrete reasoning effort decision produced by [`AutoThinkingClassifier`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffortDecision {
    /// Final clamped [`ThinkingEffort`] to send to the model provider.
    pub effort: ThinkingEffort,
    /// Unclamped target effort prior to model capability clamping.
    pub raw_effort: ThinkingEffort,
    /// `true` if model capabilities or configured ceilings clamped `raw_effort`.
    pub was_clamped: bool,
    /// How the decision was produced.
    pub source: ClassificationSource,
    /// Extracted deterministic complexity signals.
    pub signals: ComplexitySignals,
    /// Human-readable, secret-redacted explanation of the classification.
    pub rationale: String,
}

/// Adaptive thinking effort classifier mapping [`EffortPolicy::Auto`] -> concrete
/// [`ThinkingEffort`] via deterministic offline rules and an optional pluggable LLM classifier.
#[derive(Default)]
pub struct AutoThinkingClassifier {
    config: AutoThinkingConfig,
    llm_backend: Option<Arc<dyn LlmEffortClassifier>>,
}

impl fmt::Debug for AutoThinkingClassifier {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AutoThinkingClassifier")
            .field("config", &self.config)
            .field(
                "llm_backend",
                &self
                    .llm_backend
                    .as_deref()
                    .map(LlmEffortClassifier::backend_id),
            )
            .finish()
    }
}

impl AutoThinkingClassifier {
    /// Construct a validated [`AutoThinkingClassifier`].
    pub fn new(config: AutoThinkingConfig) -> Result<Self, AdvancedMiddlewareError> {
        config.validate()?;
        Ok(Self {
            config,
            llm_backend: None,
        })
    }

    /// Attach an optional pluggable [`LlmEffortClassifier`] backend.
    pub fn with_llm_classifier(mut self, backend: Arc<dyn LlmEffortClassifier>) -> Self {
        self.llm_backend = Some(backend);
        self
    }

    /// Borrow the active [`AutoThinkingConfig`].
    pub const fn config(&self) -> &AutoThinkingConfig {
        &self.config
    }

    /// Synchronously classify `input` using deterministic offline rules and clamp to
    /// `supported_efforts`.
    pub fn classify_offline(
        &self,
        input: &TurnComplexityInput,
        supported_efforts: &[ThinkingEffort],
    ) -> EffortDecision {
        let signals = extract_complexity_signals(input);
        let ceiling = self.effective_ceiling(input.explicit_ultrathink);
        let raw_effort = map_score_to_effort(signals.total_score, &self.config.thresholds);
        let (effort, was_clamped) = clamp_effort_to_supported(
            raw_effort,
            supported_efforts,
            self.config.min_auto_effort,
            ceiling,
        );
        let rationale = format!(
            "offline score={} (code_bytes={}, files={}, debug={}, arch={}, sec={}, retries={}) -> {raw_effort} (clamped={was_clamped}, effective={effort})",
            signals.total_score,
            signals.detected_code_bytes,
            signals.effective_file_scope,
            signals.debugging_keyword_hits,
            signals.architecture_keyword_hits,
            signals.security_concurrency_keyword_hits,
            signals.tool_failure_retries,
        );

        EffortDecision {
            effort,
            raw_effort,
            was_clamped,
            source: ClassificationSource::OfflineRules,
            signals,
            rationale,
        }
    }

    /// Resolve an [`EffortPolicy`] into a concrete [`EffortDecision`].
    ///
    /// - [`EffortPolicy::Persistent`] clamps the pinned effort directly to `supported_efforts`.
    /// - [`EffortPolicy::Inherit`] uses `parent_effort` (falling back to
    ///   `config.default_fallback_effort`).
    /// - [`EffortPolicy::Auto`] short-circuits when `<= 1` eligible tier exists, consults the
    ///   optional [`LlmEffortClassifier`] if configured (validating fail-closed against
    ///   `allowed_efforts` and optionally falling back to offline rules), or runs deterministic
    ///   offline rules directly.
    pub async fn resolve_policy(
        &self,
        policy: EffortPolicy,
        parent_effort: Option<ThinkingEffort>,
        input: &TurnComplexityInput,
        supported_efforts: &[ThinkingEffort],
    ) -> Result<EffortDecision, AdvancedMiddlewareError> {
        match policy {
            EffortPolicy::Persistent(pinned) => {
                let (effort, was_clamped) = clamp_effort_to_supported(
                    pinned,
                    supported_efforts,
                    ThinkingEffort::Off,
                    ThinkingEffort::Max,
                );
                Ok(EffortDecision {
                    effort,
                    raw_effort: pinned,
                    was_clamped,
                    source: ClassificationSource::ExplicitPolicy,
                    signals: ComplexitySignals::default(),
                    rationale: format!(
                        "explicit persistent effort policy `{pinned}` -> `{effort}`"
                    ),
                })
            }
            EffortPolicy::Inherit => {
                let target = parent_effort.unwrap_or(self.config.default_fallback_effort);
                let (effort, was_clamped) = clamp_effort_to_supported(
                    target,
                    supported_efforts,
                    ThinkingEffort::Off,
                    ThinkingEffort::Max,
                );
                Ok(EffortDecision {
                    effort,
                    raw_effort: target,
                    was_clamped,
                    source: ClassificationSource::ExplicitPolicy,
                    signals: ComplexitySignals::default(),
                    rationale: format!("inherited effort policy `{target}` -> `{effort}`"),
                })
            }
            EffortPolicy::Auto => self.classify_auto(input, supported_efforts).await,
        }
    }

    async fn classify_auto(
        &self,
        input: &TurnComplexityInput,
        supported_efforts: &[ThinkingEffort],
    ) -> Result<EffortDecision, AdvancedMiddlewareError> {
        let signals = extract_complexity_signals(input);
        let ceiling = self.effective_ceiling(input.explicit_ultrathink);
        let eligible =
            eligible_auto_efforts(supported_efforts, self.config.min_auto_effort, ceiling);

        // Short-circuit without invoking any LLM judge when zero or one eligible tier exists.
        if eligible.is_empty() {
            let (effort, was_clamped) = clamp_effort_to_supported(
                self.config.min_auto_effort,
                supported_efforts,
                ThinkingEffort::Off,
                ceiling,
            );
            return Ok(EffortDecision {
                effort,
                raw_effort: self.config.min_auto_effort,
                was_clamped,
                source: ClassificationSource::SingleSupportedTier,
                signals,
                rationale: format!(
                    "no controllable auto effort tiers under ceiling `{ceiling}`; clamped to `{effort}`"
                ),
            });
        }

        if let [only_tier] = eligible.as_slice() {
            return Ok(EffortDecision {
                effort: *only_tier,
                raw_effort: *only_tier,
                was_clamped: false,
                source: ClassificationSource::SingleSupportedTier,
                signals,
                rationale: format!(
                    "model exposes single eligible auto effort tier `{only_tier}`; skipped judge call"
                ),
            });
        }

        let Some(backend) = &self.llm_backend else {
            return Ok(self.classify_offline(input, supported_efforts));
        };

        let active_text = input
            .solution_space
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| input.prompt.trim());
        let bounded_text = truncate_text(active_text, MAX_PROMPT_SCAN_BYTES).to_owned();

        let request = LlmClassificationRequest {
            input_text: bounded_text,
            is_solution_space: signals.used_solution_space,
            allowed_efforts: eligible.clone(),
            signals: signals.clone(),
        };

        let backend_id = backend.backend_id().to_owned();
        let is_local = backend.is_local_bucket_model();
        match backend.classify(&request).await {
            Ok(response) => {
                // Online judges MUST return one of `allowed_efforts`; local 3-bucket models are
                // clamped under an Xhigh ceiling so `Hard` never snaps upward to `Max`.
                let effective_ceiling = if is_local {
                    ceiling.min(ThinkingEffort::Xhigh)
                } else {
                    if !eligible.contains(&response.effort) {
                        return self.handle_llm_failure(
                            &backend_id,
                            &format!(
                                "judge returned unsupported effort `{}` (allowed: {eligible:?})",
                                response.effort
                            ),
                            input,
                            supported_efforts,
                        );
                    }
                    ceiling
                };
                let (effort, was_clamped) = clamp_effort_to_supported(
                    response.effort,
                    supported_efforts,
                    self.config.min_auto_effort,
                    effective_ceiling,
                );
                let rationale = response.rationale.map_or_else(
                    || format!("classified by `{backend_id}` as `{effort}`"),
                    |text| redact_sensitive_text(&text),
                );
                Ok(EffortDecision {
                    effort,
                    raw_effort: response.effort,
                    was_clamped,
                    source: ClassificationSource::LlmClassifier { backend_id },
                    signals,
                    rationale,
                })
            }
            Err(error) => {
                self.handle_llm_failure(&backend_id, &error.to_string(), input, supported_efforts)
            }
        }
    }

    fn handle_llm_failure(
        &self,
        backend_id: &str,
        reason: &str,
        input: &TurnComplexityInput,
        supported_efforts: &[ThinkingEffort],
    ) -> Result<EffortDecision, AdvancedMiddlewareError> {
        if !self.config.fallback_to_offline_on_llm_error {
            return Err(AdvancedMiddlewareError::backend_failed(
                "auto_thinking",
                format!("classifier `{backend_id}` failed: {reason}"),
            ));
        }
        let mut fallback = self.classify_offline(input, supported_efforts);
        fallback.source = ClassificationSource::OfflineFallbackAfterBackendError {
            backend_id: backend_id.to_owned(),
        };
        fallback.rationale = format!(
            "fallback to offline rules after `{backend_id}` failure ({}); {}",
            redact_sensitive_text(reason),
            fallback.rationale
        );
        Ok(fallback)
    }

    const fn effective_ceiling(&self, explicit_ultrathink: bool) -> ThinkingEffort {
        if explicit_ultrathink {
            ThinkingEffort::Max
        } else {
            self.config.max_auto_effort
        }
    }
}

fn eligible_auto_efforts(
    supported_efforts: &[ThinkingEffort],
    min_floor: ThinkingEffort,
    ceiling: ThinkingEffort,
) -> Vec<ThinkingEffort> {
    let default_ladder = [
        ThinkingEffort::Low,
        ThinkingEffort::Medium,
        ThinkingEffort::High,
        ThinkingEffort::Max,
    ];
    let source = if supported_efforts.is_empty() {
        default_ladder.as_slice()
    } else {
        supported_efforts
    };
    let mut eligible: Vec<ThinkingEffort> = source
        .iter()
        .copied()
        .filter(|effort| *effort >= min_floor && *effort <= ceiling)
        .collect();
    eligible.sort();
    eligible.dedup();
    eligible
}

fn truncate_text(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    text.get(..end).unwrap_or("")
}
