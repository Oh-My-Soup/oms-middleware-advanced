//! Adaptive per-turn reasoning effort classification (`auto_thinking`).
//!
//! Evaluates prompt and turn complexity signals (code size, multi-file scope,
//! debugging/architecture keywords, and tool failure retries) to map
//! [`oms_contracts::EffortPolicy::Auto`] onto a concrete [`oms_contracts::ThinkingEffort`]
//! (`Low`, `Medium`, `High`, or `Max`) using deterministic offline scoring rules with an
//! optional pluggable LLM classifier ([`LlmEffortClassifier`]).

#![cfg(feature = "auto_thinking")]

mod classifier;
mod rules;

pub use self::{
    classifier::{
        AutoThinkingClassifier, AutoThinkingConfig, ClassificationSource, ComplexityThresholds,
        EffortDecision, LlmClassificationRequest, LlmClassificationResponse, LlmEffortClassifier,
        LocalDifficultyBucket, MAX_PROMPT_SCAN_BYTES, MAX_REFERENCED_FILES, TurnComplexityInput,
    },
    rules::{ComplexitySignals, clamp_effort_to_supported, extract_complexity_signals},
};
