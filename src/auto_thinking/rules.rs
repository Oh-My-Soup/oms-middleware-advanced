//! Deterministic offline complexity signal extraction, integer scoring, and model effort
//! clamping for `auto_thinking`.

use std::collections::BTreeSet;

use oms_contracts::ThinkingEffort;
use serde::{Deserialize, Serialize};

use crate::auto_thinking::{
    ComplexityThresholds, MAX_PROMPT_SCAN_BYTES, MAX_REFERENCED_FILES, TurnComplexityInput,
};

const DEBUGGING_KEYWORDS: &[&str] = &[
    "debug",
    "race condition",
    "deadlock",
    "heisenbug",
    "root cause",
    "stack trace",
    "backtrace",
    "memory leak",
    "use-after-free",
    "segfault",
    "undefined behavior",
    "bisect",
    "flaky",
    "intermittent",
    "panic",
    "regression",
    "investigate",
    "diagnose",
    "crash",
    "corrupt",
    "hangs",
    "timeout",
];

const ARCHITECTURE_KEYWORDS: &[&str] = &[
    "architecture",
    "architectural",
    "refactor",
    "redesign",
    "migrate",
    "migration",
    "protocol",
    "state machine",
    "consensus",
    "distributed",
    "confinement",
    "threat model",
    "security audit",
    "cryptographic",
    "compiler",
    "formal verification",
    "invariant",
    "backward-compatible",
    "zero-downtime",
    "multi-module",
    "rfc",
    "end-to-end",
    "cross-platform",
];

const SECURITY_CONCURRENCY_KEYWORDS: &[&str] = &[
    "toctou",
    "symlink",
    "sandbox",
    "privilege escalation",
    "injection",
    "traversal",
    "linearizability",
    "fencing",
    "idempotency",
    "atomic",
    "reentrancy",
    "lock-free",
    "async cancellation",
];

const MULTI_FILE_PHRASES: &[&str] = &[
    "across all",
    "multiple files",
    "every crate",
    "workspace-wide",
    "all modules",
    "codebase-wide",
    "entire repository",
];

const LOW_SIGNAL_ACK_PHRASES: &[&str] = &[
    "ok",
    "okay",
    "yes",
    "no",
    "thanks",
    "thank you",
    "continue",
    "go ahead",
    "looks good",
    "lgtm",
    "proceed",
];

const FILE_EXTENSIONS: &[&str] = &[
    ".rs", ".ts", ".tsx", ".js", ".jsx", ".py", ".go", ".c", ".cc", ".cpp", ".h", ".hpp", ".java",
    ".kt", ".swift", ".toml", ".yml", ".yaml", ".json", ".sql", ".md", ".proto", ".wit",
];

/// Structured complexity signals extracted deterministically from a [`TurnComplexityInput`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComplexitySignals {
    /// Word count of the scanned input text.
    pub prompt_words: usize,
    /// Combined code byte volume (explicit `code_bytes` + fenced code blocks inside text).
    pub detected_code_bytes: usize,
    /// Combined code line count (explicit `code_lines` + fenced code blocks inside text).
    pub detected_code_lines: usize,
    /// Effective number of distinct files in scope.
    pub effective_file_scope: usize,
    /// Number of distinct debugging/root-cause keywords matched.
    pub debugging_keyword_hits: usize,
    /// Number of distinct architecture/design keywords matched.
    pub architecture_keyword_hits: usize,
    /// Number of distinct security/concurrency keywords matched.
    pub security_concurrency_keyword_hits: usize,
    /// Recent tool failure retry count attached to this turn.
    pub tool_failure_retries: u32,
    /// Deterministic integer complexity score derived from all signals.
    pub total_score: u32,
    /// Whether `solution_space` was non-blank and used as the primary text signal.
    pub used_solution_space: bool,
}

/// Extract deterministic offline complexity signals from `input`.
pub fn extract_complexity_signals(input: &TurnComplexityInput) -> ComplexitySignals {
    let trimmed_solution = input
        .solution_space
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let (active_text, used_solution_space) = match trimmed_solution {
        Some(space) => (space, true),
        None => (input.prompt.trim(), false),
    };

    let bounded = truncate_utf8_boundary(active_text, MAX_PROMPT_SCAN_BYTES);
    let lower = bounded.to_ascii_lowercase();
    let prompt_words = bounded.split_whitespace().count();

    let (fenced_bytes, fenced_lines) = scan_fenced_code_blocks(bounded);
    let detected_code_bytes = input.code_bytes.saturating_add(fenced_bytes);
    let detected_code_lines = input.code_lines.saturating_add(fenced_lines);

    let mut distinct_files = BTreeSet::new();
    for path in input.referenced_files.iter().take(MAX_REFERENCED_FILES) {
        let cleaned = path.trim();
        if !cleaned.is_empty() {
            distinct_files.insert(cleaned.to_owned());
        }
    }
    collect_path_tokens(bounded, &mut distinct_files);

    let phrase_boost_files = if MULTI_FILE_PHRASES
        .iter()
        .any(|phrase| lower.contains(phrase))
    {
        4usize
    } else {
        0usize
    };
    let effective_file_scope = distinct_files
        .len()
        .max(input.estimated_file_count.unwrap_or(0))
        .max(phrase_boost_files);

    let debugging_keyword_hits = count_keyword_hits(&lower, DEBUGGING_KEYWORDS);
    let architecture_keyword_hits = count_keyword_hits(&lower, ARCHITECTURE_KEYWORDS);
    let security_concurrency_keyword_hits =
        count_keyword_hits(&lower, SECURITY_CONCURRENCY_KEYWORDS);

    let is_low_signal_ack = LOW_SIGNAL_ACK_PHRASES.contains(&lower.as_str())
        && detected_code_bytes == 0
        && input.tool_failure_retries == 0
        && effective_file_scope == 0;

    let total_score = if is_low_signal_ack {
        0
    } else {
        compute_complexity_score(&ScoreInputs {
            prompt_words,
            prompt_lines: bounded.lines().count(),
            code_bytes: detected_code_bytes,
            code_lines: detected_code_lines,
            file_scope: effective_file_scope,
            debugging_hits: debugging_keyword_hits,
            architecture_hits: architecture_keyword_hits,
            security_hits: security_concurrency_keyword_hits,
            tool_failure_retries: input.tool_failure_retries,
            prior_turn_count: input.prior_turn_count,
            bounded_text: bounded,
        })
    };

    ComplexitySignals {
        prompt_words,
        detected_code_bytes,
        detected_code_lines,
        effective_file_scope,
        debugging_keyword_hits,
        architecture_keyword_hits,
        security_concurrency_keyword_hits,
        tool_failure_retries: input.tool_failure_retries,
        total_score,
        used_solution_space,
    }
}

/// Map extracted [`ComplexitySignals`] onto a raw [`ThinkingEffort`] (`Low`, `Medium`, `High`,
/// or `Max`) using validated `thresholds`.
pub(crate) const fn map_score_to_effort(
    score: u32,
    thresholds: &ComplexityThresholds,
) -> ThinkingEffort {
    if score >= thresholds.max_score {
        ThinkingEffort::Max
    } else if score >= thresholds.high_score {
        ThinkingEffort::High
    } else if score >= thresholds.medium_score {
        ThinkingEffort::Medium
    } else {
        ThinkingEffort::Low
    }
}

/// Clamp `desired` effort into `supported_efforts` while respecting `[min_floor, ceiling]`.
///
/// Mirrors `oms-model-catalog` clamping rules:
/// - When `supported_efforts` is empty, defaults to `[Low, Medium, High, Max]`.
/// - Applies `ceiling` first so auto-classification never snaps upward into an excluded tier.
/// - Picks exact match when available, otherwise highest supported effort `<= capped`, otherwise
///   the lowest supported effort that does not exceed `ceiling` (or [`ThinkingEffort::Off`]).
pub fn clamp_effort_to_supported(
    desired: ThinkingEffort,
    supported_efforts: &[ThinkingEffort],
    min_floor: ThinkingEffort,
    ceiling: ThinkingEffort,
) -> (ThinkingEffort, bool) {
    let default_ladder = [
        ThinkingEffort::Low,
        ThinkingEffort::Medium,
        ThinkingEffort::High,
        ThinkingEffort::Max,
    ];
    let mut ladder: Vec<ThinkingEffort> = if supported_efforts.is_empty() {
        default_ladder.to_vec()
    } else {
        supported_efforts.to_vec()
    };
    ladder.sort();
    ladder.dedup();

    let floored = if desired < min_floor {
        min_floor
    } else {
        desired
    };
    let capped = if floored > ceiling { ceiling } else { floored };

    let effective = if ladder.contains(&capped) {
        capped
    } else if let Some(lower_or_eq) = ladder
        .iter()
        .copied()
        .rev()
        .find(|candidate| *candidate <= capped)
    {
        lower_or_eq
    } else {
        let min_supported = ladder.first().copied().unwrap_or(ThinkingEffort::Off);
        if min_supported > ceiling {
            ThinkingEffort::Off
        } else {
            min_supported
        }
    };

    let was_clamped = effective != desired;
    (effective, was_clamped)
}

struct ScoreInputs<'text> {
    prompt_words: usize,
    prompt_lines: usize,
    code_bytes: usize,
    code_lines: usize,
    file_scope: usize,
    debugging_hits: usize,
    architecture_hits: usize,
    security_hits: usize,
    tool_failure_retries: u32,
    prior_turn_count: u32,
    bounded_text: &'text str,
}

fn compute_complexity_score(inputs: &ScoreInputs<'_>) -> u32 {
    let mut score = 0u32;

    // 1. Code volume score.
    let code_score: u32 = if inputs.code_bytes >= 8_000 || inputs.code_lines >= 250 {
        45
    } else if inputs.code_bytes >= 2_000 || inputs.code_lines >= 80 {
        30
    } else if inputs.code_bytes >= 400 || inputs.code_lines >= 20 {
        15
    } else if inputs.code_bytes > 0 || inputs.code_lines > 0 {
        5
    } else {
        0
    };
    score = score.saturating_add(code_score);

    // 2. Multi-file scope score.
    let scope_score: u32 = match inputs.file_scope {
        0 => 0,
        1 => 6,
        2..=3 => 18,
        4..=7 => 32,
        _ => 45,
    };
    score = score.saturating_add(scope_score);

    // 3. Debugging keyword score (capped at 40).
    let debug_u32 = u32::try_from(inputs.debugging_hits).unwrap_or(u32::MAX);
    score = score.saturating_add(debug_u32.saturating_mul(14).min(40));

    // 4. Architecture & design keyword score (capped at 45).
    let arch_u32 = u32::try_from(inputs.architecture_hits).unwrap_or(u32::MAX);
    score = score.saturating_add(arch_u32.saturating_mul(15).min(45));

    // 5. Security & concurrency keyword score (capped at 36).
    let sec_u32 = u32::try_from(inputs.security_hits).unwrap_or(u32::MAX);
    score = score.saturating_add(sec_u32.saturating_mul(18).min(36));

    // 6. Tool failure retry escalation (capped at 60).
    score = score.saturating_add(inputs.tool_failure_retries.saturating_mul(16).min(60));

    // 7. Prompt length and structured multi-step specification cues.
    let length_score: u32 = if inputs.prompt_words >= 200 {
        20
    } else if inputs.prompt_words >= 75 {
        12
    } else if inputs.prompt_words >= 25 {
        6
    } else {
        0
    };
    score = score.saturating_add(length_score);

    let checklist_lines = inputs
        .bounded_text
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            trimmed.starts_with("- ")
                || trimmed.starts_with("* ")
                || trimmed.starts_with("1. ")
                || trimmed.starts_with("2. ")
                || trimmed.starts_with("3. ")
        })
        .count();
    if checklist_lines >= 3 || inputs.prompt_lines >= 12 {
        score = score.saturating_add(10);
    }

    // 8. Sustained deep multi-turn session context contributes a small bump.
    if inputs.prior_turn_count >= 10 {
        score = score.saturating_add(8);
    }

    score
}

fn scan_fenced_code_blocks(text: &str) -> (usize, usize) {
    let mut in_fence = false;
    let mut bytes = 0usize;
    let mut lines = 0usize;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            bytes = bytes.saturating_add(line.len());
            lines = lines.saturating_add(1);
        }
    }
    (bytes, lines)
}

fn collect_path_tokens(text: &str, out: &mut BTreeSet<String>) {
    for raw in text.split_whitespace() {
        if out.len() >= MAX_REFERENCED_FILES {
            break;
        }
        let token = raw.trim_matches(|ch: char| {
            matches!(
                ch,
                '`' | '\'' | '"' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}' | '.'
            )
        });
        if token.len() < 3 || token.len() > 200 || token.contains("://") {
            continue;
        }
        let lower = token.to_ascii_lowercase();
        let has_known_ext = FILE_EXTENSIONS.iter().any(|ext| lower.ends_with(ext));
        let looks_like_rel_path = token.contains('/') && !token.starts_with('/');
        if has_known_ext || (looks_like_rel_path && token.contains('.')) {
            out.insert(token.to_owned());
        }
    }
}

fn count_keyword_hits(lower_text: &str, keywords: &[&str]) -> usize {
    keywords
        .iter()
        .filter(|keyword| contains_keyword_phrase(lower_text, keyword))
        .count()
}

fn contains_keyword_phrase(lower_text: &str, phrase: &str) -> bool {
    let mut search_from = 0usize;
    while let Some(tail) = lower_text.get(search_from..) {
        let Some(rel_idx) = tail.find(phrase) else {
            return false;
        };
        let match_start = search_from.saturating_add(rel_idx);
        let match_end = match_start.saturating_add(phrase.len());

        let left_ok = match_start == 0
            || lower_text
                .get(..match_start)
                .and_then(|prefix| prefix.chars().next_back())
                .is_none_or(|ch| !ch.is_ascii_alphanumeric());
        let right_ok = match_end >= lower_text.len()
            || lower_text
                .get(match_end..)
                .and_then(|suffix| suffix.chars().next())
                .is_none_or(|ch| !ch.is_ascii_alphanumeric());

        if left_ok && right_ok {
            return true;
        }
        search_from = match_start.saturating_add(1);
        while search_from < lower_text.len() && !lower_text.is_char_boundary(search_from) {
            search_from = search_from.saturating_add(1);
        }
    }
    false
}

fn truncate_utf8_boundary(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    text.get(..end).unwrap_or("")
}
