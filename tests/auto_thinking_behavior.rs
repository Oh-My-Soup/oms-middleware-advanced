//! Behavioral integration tests for the `auto_thinking` complexity classifier and policy
//! resolution subsystem.

#![cfg(feature = "auto_thinking")]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use async_trait::async_trait;
use oms_contracts::{EffortPolicy, ThinkingEffort};
use oms_middleware_advanced::{
    AdvancedMiddlewareError, AutoThinkingClassifier, AutoThinkingConfig, ClassificationSource,
    LlmClassificationRequest, LlmClassificationResponse, LlmEffortClassifier,
    LocalDifficultyBucket, TurnComplexityInput,
};

struct RecordingLlmClassifier {
    id: String,
    local: bool,
    calls: AtomicUsize,
    response: Result<LlmClassificationResponse, AdvancedMiddlewareError>,
}

impl RecordingLlmClassifier {
    fn online(effort: ThinkingEffort) -> Self {
        Self {
            id: "mock-online-judge".to_owned(),
            local: false,
            calls: AtomicUsize::new(0),
            response: Ok(LlmClassificationResponse {
                effort,
                rationale: Some("judge selected tier".to_owned()),
            }),
        }
    }

    fn local_bucket(bucket: LocalDifficultyBucket) -> Self {
        Self {
            id: "mock-local-judge".to_owned(),
            local: true,
            calls: AtomicUsize::new(0),
            response: Ok(LlmClassificationResponse::from_local_bucket(
                bucket,
                "local 3-bucket judge",
            )),
        }
    }

    fn failing(reason: &str) -> Self {
        Self {
            id: "failing-judge".to_owned(),
            local: false,
            calls: AtomicUsize::new(0),
            response: Err(AdvancedMiddlewareError::backend_failed(
                "auto_thinking",
                reason,
            )),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl LlmEffortClassifier for RecordingLlmClassifier {
    fn backend_id(&self) -> &str {
        &self.id
    }

    fn is_local_bucket_model(&self) -> bool {
        self.local
    }

    async fn classify(
        &self,
        _request: &LlmClassificationRequest,
    ) -> Result<LlmClassificationResponse, AdvancedMiddlewareError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.response.clone()
    }
}

#[test]
fn simple_prompt_classifies_as_low_effort() {
    let classifier = AutoThinkingClassifier::default();
    let input = TurnComplexityInput::from_prompt("Rename local variable `foo` to `count`.");
    let decision = classifier.classify_offline(&input, &[]);
    assert_eq!(decision.effort, ThinkingEffort::Low);
    assert_eq!(decision.source, ClassificationSource::OfflineRules);
    assert!(!decision.was_clamped);
}

#[test]
fn low_signal_acknowledgement_stays_low_effort() {
    let classifier = AutoThinkingClassifier::default();
    let input = TurnComplexityInput::from_prompt("looks good");
    let decision = classifier.classify_offline(&input, &[]);
    assert_eq!(decision.effort, ThinkingEffort::Low);
    assert_eq!(decision.signals.total_score, 0);
}

#[test]
fn single_file_moderate_change_classifies_as_medium_effort() {
    let classifier = AutoThinkingClassifier::default();
    let input = TurnComplexityInput {
        prompt: "Update parser error messages in src/config.rs and src/validator.rs and add unit tests covering empty input and malformed fields.".to_owned(),
        code_bytes: 600,
        code_lines: 25,
        ..TurnComplexityInput::default()
    };
    let decision = classifier.classify_offline(&input, &[]);
    assert_eq!(decision.effort, ThinkingEffort::Medium);
    assert!(decision.signals.effective_file_scope >= 2);
}

#[test]
fn multi_file_debugging_with_retries_escalates_to_high_effort() {
    let classifier = AutoThinkingClassifier::default();
    let input = TurnComplexityInput {
        prompt: "Debug the intermittent race condition and deadlock in src/runtime.rs, src/lock.rs, and src/state.rs.".to_owned(),
        tool_failure_retries: 2,
        ..TurnComplexityInput::default()
    };
    let decision = classifier.classify_offline(&input, &[]);
    assert_eq!(decision.effort, ThinkingEffort::High);
    assert!(decision.signals.debugging_keyword_hits >= 3);
    assert_eq!(decision.signals.tool_failure_retries, 2);
}

#[test]
fn large_architecture_security_refactor_escalates_to_max_effort() {
    let classifier = AutoThinkingClassifier::default();
    let input = TurnComplexityInput {
        prompt: "Redesign the distributed consensus state machine architecture across all crates with formal verification invariants, TOCTOU confinement checks, and symlink traversal hardening.".to_owned(),
        code_bytes: 9_500,
        code_lines: 310,
        estimated_file_count: Some(12),
        tool_failure_retries: 1,
        ..TurnComplexityInput::default()
    };
    let decision = classifier.classify_offline(&input, &[]);
    assert_eq!(decision.effort, ThinkingEffort::Max);
    assert!(decision.signals.architecture_keyword_hits >= 3);
    assert!(decision.signals.security_concurrency_keyword_hits >= 2);
}

#[test]
fn tool_failure_retries_escalate_effort_monotonically() {
    let classifier = AutoThinkingClassifier::default();
    let mut base = TurnComplexityInput::from_prompt("Fix failing check in src/lib.rs");
    let first = classifier.classify_offline(&base, &[]);

    base.tool_failure_retries = 2;
    let after_two = classifier.classify_offline(&base, &[]);

    base.tool_failure_retries = 4;
    let after_four = classifier.classify_offline(&base, &[]);

    assert!(after_two.signals.total_score > first.signals.total_score);
    assert!(after_four.signals.total_score > after_two.signals.total_score);
    assert!(after_two.effort >= first.effort);
    assert!(after_four.effort >= after_two.effort);
}

#[test]
fn fenced_code_blocks_and_inline_paths_contribute_to_complexity_score() {
    let classifier = AutoThinkingClassifier::default();
    let mut body = String::from("Refactor src/a.rs, src/b.rs, src/c.rs, src/d.rs:\n```rust\n");
    for line_num in 0..90 {
        body.push_str("let value_");
        body.push_str(&line_num.to_string());
        body.push_str(" = compute_step(");
        body.push_str(&line_num.to_string());
        body.push_str(");\n");
    }
    body.push_str("```\n");

    let decision = classifier.classify_offline(&TurnComplexityInput::from_prompt(body), &[]);
    assert!(decision.signals.detected_code_lines >= 90);
    assert!(decision.signals.detected_code_bytes >= 2_000);
    assert!(decision.signals.effective_file_scope >= 4);
    assert!(decision.effort >= ThinkingEffort::High);
}

#[test]
fn solution_space_overrides_prompt_text_when_non_blank() {
    let classifier = AutoThinkingClassifier::default();
    let input = TurnComplexityInput {
        prompt: "ok".to_owned(),
        solution_space: Some(
            "Open-ended security audit and protocol state machine refactor across multiple files with deadlock root cause investigation.".to_owned(),
        ),
        ..TurnComplexityInput::default()
    };
    let decision = classifier.classify_offline(&input, &[]);
    assert!(decision.signals.used_solution_space);
    assert!(decision.effort >= ThinkingEffort::High);
}

#[test]
fn model_clamping_respects_supported_ladder_and_ceiling() {
    let config = AutoThinkingConfig {
        max_auto_effort: ThinkingEffort::High,
        ..AutoThinkingConfig::default()
    };
    let classifier = AutoThinkingClassifier::new(config).unwrap();
    let hard_input = TurnComplexityInput {
        prompt: "Redesign architecture, security audit, formal verification, TOCTOU confinement across all crates.".to_owned(),
        code_bytes: 12_000,
        estimated_file_count: Some(10),
        tool_failure_retries: 2,
        ..TurnComplexityInput::default()
    };

    let clamped_by_ceiling = classifier.classify_offline(
        &hard_input,
        &[
            ThinkingEffort::Low,
            ThinkingEffort::Medium,
            ThinkingEffort::High,
            ThinkingEffort::Max,
        ],
    );
    assert_eq!(clamped_by_ceiling.raw_effort, ThinkingEffort::Max);
    assert_eq!(clamped_by_ceiling.effort, ThinkingEffort::High);
    assert!(clamped_by_ceiling.was_clamped);

    let clamped_by_model =
        classifier.classify_offline(&hard_input, &[ThinkingEffort::Low, ThinkingEffort::Medium]);
    assert_eq!(clamped_by_model.effort, ThinkingEffort::Medium);
    assert!(clamped_by_model.was_clamped);
}

#[test]
fn explicit_ultrathink_lifts_auto_ceiling_to_max() {
    let config = AutoThinkingConfig {
        max_auto_effort: ThinkingEffort::Xhigh,
        ..AutoThinkingConfig::default()
    };
    let classifier = AutoThinkingClassifier::new(config).unwrap();
    let input = TurnComplexityInput {
        prompt: "Redesign architecture, security audit, formal verification, TOCTOU confinement across all crates.".to_owned(),
        code_bytes: 12_000,
        estimated_file_count: Some(10),
        explicit_ultrathink: true,
        ..TurnComplexityInput::default()
    };
    let decision = classifier.classify_offline(
        &input,
        &[
            ThinkingEffort::Low,
            ThinkingEffort::Medium,
            ThinkingEffort::High,
            ThinkingEffort::Xhigh,
            ThinkingEffort::Max,
        ],
    );
    assert_eq!(decision.effort, ThinkingEffort::Max);
    assert!(!decision.was_clamped);
}

#[tokio::test]
async fn persistent_and_inherit_policies_bypass_auto_scoring() {
    let judge = Arc::new(RecordingLlmClassifier::online(ThinkingEffort::Max));
    let classifier = AutoThinkingClassifier::default().with_llm_classifier(Arc::clone(&judge) as _);
    let input = TurnComplexityInput::from_prompt("trivial");

    let persistent = classifier
        .resolve_policy(
            EffortPolicy::Persistent(ThinkingEffort::High),
            None,
            &input,
            &[ThinkingEffort::Low, ThinkingEffort::High],
        )
        .await
        .unwrap();
    assert_eq!(persistent.effort, ThinkingEffort::High);
    assert_eq!(persistent.source, ClassificationSource::ExplicitPolicy);

    let inherited = classifier
        .resolve_policy(
            EffortPolicy::Inherit,
            Some(ThinkingEffort::Medium),
            &input,
            &[
                ThinkingEffort::Low,
                ThinkingEffort::Medium,
                ThinkingEffort::High,
            ],
        )
        .await
        .unwrap();
    assert_eq!(inherited.effort, ThinkingEffort::Medium);
    assert_eq!(inherited.source, ClassificationSource::ExplicitPolicy);
    assert_eq!(judge.call_count(), 0);
}

#[tokio::test]
async fn single_supported_tier_short_circuits_without_calling_llm_backend() {
    let judge = Arc::new(RecordingLlmClassifier::online(ThinkingEffort::High));
    let classifier = AutoThinkingClassifier::default().with_llm_classifier(Arc::clone(&judge) as _);
    let input = TurnComplexityInput::from_prompt("Investigate race condition");

    let decision = classifier
        .resolve_policy(EffortPolicy::Auto, None, &input, &[ThinkingEffort::Medium])
        .await
        .unwrap();
    assert_eq!(decision.effort, ThinkingEffort::Medium);
    assert_eq!(decision.source, ClassificationSource::SingleSupportedTier);
    assert_eq!(judge.call_count(), 0);
}

#[tokio::test]
async fn pluggable_llm_classifier_selects_validated_effort_and_local_bucket_caps_at_xhigh() {
    let online_judge = Arc::new(RecordingLlmClassifier::online(ThinkingEffort::High));
    let online_classifier =
        AutoThinkingClassifier::default().with_llm_classifier(Arc::clone(&online_judge) as _);
    let decision = online_classifier
        .resolve_policy(
            EffortPolicy::Auto,
            None,
            &TurnComplexityInput::from_prompt("Refactor middleware state machine"),
            &[
                ThinkingEffort::Low,
                ThinkingEffort::Medium,
                ThinkingEffort::High,
                ThinkingEffort::Max,
            ],
        )
        .await
        .unwrap();
    assert_eq!(decision.effort, ThinkingEffort::High);
    assert_eq!(
        decision.source,
        ClassificationSource::LlmClassifier {
            backend_id: "mock-online-judge".to_owned(),
        }
    );
    assert_eq!(online_judge.call_count(), 1);

    // Local 3-bucket Hard -> Xhigh must NOT snap upward into Max on a sparse [Low, Max] model!
    let local_judge = Arc::new(RecordingLlmClassifier::local_bucket(
        LocalDifficultyBucket::Hard,
    ));
    let local_classifier = AutoThinkingClassifier::default().with_llm_classifier(local_judge);
    let sparse_decision = local_classifier
        .resolve_policy(
            EffortPolicy::Auto,
            None,
            &TurnComplexityInput::from_prompt("Hard open-ended task"),
            &[ThinkingEffort::Low, ThinkingEffort::Max],
        )
        .await
        .unwrap();
    assert_eq!(sparse_decision.effort, ThinkingEffort::Low);
    assert!(sparse_decision.was_clamped);
}

#[tokio::test]
async fn unsupported_llm_effort_or_backend_failure_falls_back_or_fails_closed() {
    // 1. Default config falls back cleanly to deterministic offline rules on failure.
    let failing = Arc::new(RecordingLlmClassifier::failing(
        "timeout with sk-proj-secret123456",
    ));
    let fallback_classifier = AutoThinkingClassifier::default().with_llm_classifier(failing);
    let fallback_decision = fallback_classifier
        .resolve_policy(
            EffortPolicy::Auto,
            None,
            &TurnComplexityInput::from_prompt("Rename variable"),
            &[ThinkingEffort::Low, ThinkingEffort::High],
        )
        .await
        .unwrap();
    assert_eq!(fallback_decision.effort, ThinkingEffort::Low);
    assert!(matches!(
        fallback_decision.source,
        ClassificationSource::OfflineFallbackAfterBackendError { .. }
    ));
    assert!(!fallback_decision.rationale.contains("sk-proj-secret123456"));

    // 2. Fail-closed config rejects unsupported effort from online judge.
    let bad_choice = Arc::new(RecordingLlmClassifier::online(ThinkingEffort::Max));
    let strict_config = AutoThinkingConfig {
        max_auto_effort: ThinkingEffort::High,
        fallback_to_offline_on_llm_error: false,
        ..AutoThinkingConfig::default()
    };
    let strict_classifier = AutoThinkingClassifier::new(strict_config)
        .unwrap()
        .with_llm_classifier(bad_choice);
    let err = strict_classifier
        .resolve_policy(
            EffortPolicy::Auto,
            None,
            &TurnComplexityInput::from_prompt("Refactor modules"),
            &[ThinkingEffort::Low, ThinkingEffort::High],
        )
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        AdvancedMiddlewareError::BackendFailed {
            subsystem: "auto_thinking",
            ..
        }
    ));
}

#[test]
fn debug_output_redacts_prompt_content_and_secrets() {
    let input = TurnComplexityInput::from_prompt("Use token sk-proj-supersecret9999999");
    let rendered = format!("{input:?}");
    assert!(!rendered.contains("sk-proj-supersecret9999999"));
    assert!(rendered.contains("prompt_bytes"));
}
