//! Secret redaction utilities for `Debug`, `Display`, diagnostics, and errors
//! (`CS-54`, `CS-56`, `R19`).
//!
//! Never emits raw bearer tokens, API keys, or key-value secret assignments into
//! diagnostic strings or error messages.

/// Canonical redaction sentinel replacing detected secret values.
pub const REDACTED_PLACEHOLDER: &str = "[REDACTED]";

/// Known provider/API key prefixes redacted whenever encountered as standalone tokens.
const SECRET_PREFIXES: &[&str] = &[
    "sk-ant-",
    "sk-proj-",
    "sk-live-",
    "sk-test-",
    "sk-",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxr-",
    "AKIA",
    "ASIA",
    "AIza",
    "glpat-",
    "npm_",
    "hf_",
];

/// Case-insensitive key names whose following value (`=`, `:`, or whitespace after `Bearer`)
/// must be redacted.
const SENSITIVE_KEY_NAMES: &[&str] = &[
    "api_key",
    "apikey",
    "api-key",
    "secret",
    "secret_key",
    "secret-key",
    "access_token",
    "refresh_token",
    "auth_token",
    "token",
    "password",
    "passwd",
    "authorization",
    "x-api-key",
    "private_key",
];

/// Maximum input bytes scanned by [`redact_sensitive_text`] to bound latency (`CS-37`).
const MAX_REDACTION_SCAN_BYTES: usize = 128 * 1024;

/// Redact likely credentials, bearer tokens, and secret assignments from `input`.
///
/// Oversized inputs are safely truncated at a UTF-8 boundary with an ellipsis marker before
/// redaction so error and `Debug` formatters remain strictly bounded (`CS-37`).
pub fn redact_sensitive_text(input: &str) -> String {
    let bounded = truncate_utf8_boundary(input, MAX_REDACTION_SCAN_BYTES);
    let mut output = String::with_capacity(bounded.len());
    let mut redact_next_token = false;

    for segment in split_preserving_whitespace(bounded) {
        if segment.chars().all(char::is_whitespace) {
            output.push_str(segment);
            continue;
        }

        if redact_next_token {
            output.push_str(REDACTED_PLACEHOLDER);
            redact_next_token = false;
            continue;
        }

        let trimmed_lower = segment
            .trim_matches(|ch: char| matches!(ch, '"' | '\'' | ',' | ';' | '(' | ')' | '[' | ']'))
            .to_ascii_lowercase();

        if trimmed_lower == "bearer" || trimmed_lower == "basic" {
            output.push_str(segment);
            redact_next_token = true;
            continue;
        }

        if let Some(redacted_kv) = redact_key_value_token(segment) {
            output.push_str(&redacted_kv);
            continue;
        }

        if let Some(key_candidate) = trimmed_lower.strip_suffix(':') {
            if is_sensitive_key(key_candidate) {
                output.push_str(segment);
                redact_next_token = true;
                continue;
            }
        }

        if has_secret_prefix(segment) {
            output.push_str(REDACTED_PLACEHOLDER);
        } else {
            output.push_str(segment);
        }
    }

    if bounded.len() < input.len() {
        output.push_str("...[truncated]");
    }
    output
}

fn truncate_utf8_boundary(input: &str, max_bytes: usize) -> &str {
    if input.len() <= max_bytes {
        return input;
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    input.get(..end).unwrap_or("")
}

fn split_preserving_whitespace(input: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut prev_ws: Option<bool> = None;

    for (idx, ch) in input.char_indices() {
        let is_ws = ch.is_whitespace();
        if let Some(was_ws) = prev_ws {
            if was_ws != is_ws {
                if let Some(slice) = input.get(start..idx) {
                    parts.push(slice);
                }
                start = idx;
            }
        }
        prev_ws = Some(is_ws);
    }
    if start < input.len() {
        if let Some(tail) = input.get(start..) {
            parts.push(tail);
        }
    }
    parts
}

fn redact_key_value_token(token: &str) -> Option<String> {
    for sep in ['=', ':'] {
        if let Some((raw_key, raw_val)) = token.split_once(sep) {
            if raw_val.is_empty() {
                continue;
            }
            let normalized_key = raw_key
                .trim_matches(|ch: char| matches!(ch, '"' | '\'' | '{' | '(' | '['))
                .to_ascii_lowercase();
            if is_sensitive_key(&normalized_key) {
                let trailing_punct = raw_val
                    .chars()
                    .rev()
                    .take_while(|ch| matches!(ch, ',' | ';' | '}' | ')' | ']'))
                    .collect::<String>();
                let suffix: String = trailing_punct.chars().rev().collect();
                return Some(format!("{raw_key}{sep}{REDACTED_PLACEHOLDER}{suffix}"));
            }
        }
    }
    None
}

fn is_sensitive_key(candidate: &str) -> bool {
    SENSITIVE_KEY_NAMES
        .iter()
        .any(|known| candidate == *known || candidate.ends_with(known))
}

fn has_secret_prefix(token: &str) -> bool {
    let core = token.trim_matches(|ch: char| {
        matches!(
            ch,
            '"' | '\'' | ',' | ';' | '.' | '(' | ')' | '[' | ']' | '{' | '}' | '`'
        )
    });
    if core.len() < 10 {
        return false;
    }
    SECRET_PREFIXES
        .iter()
        .any(|prefix| core.starts_with(prefix))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_bearer_tokens_api_keys_and_secret_assignments() {
        let raw = "Authorization: Bearer sk-proj-abc1234567890 api_key=mysecretvalue token:ghp_1234567890abcdef";
        let clean = redact_sensitive_text(raw);
        assert!(!clean.contains("sk-proj-abc1234567890"));
        assert!(!clean.contains("mysecretvalue"));
        assert!(!clean.contains("ghp_1234567890abcdef"));
        assert!(clean.contains(REDACTED_PLACEHOLDER));
    }

    #[test]
    fn preserves_ordinary_diagnostic_text() {
        let raw = "Advisor review budget reached limit 4 for slug code-review";
        assert_eq!(redact_sensitive_text(raw), raw);
    }
}
