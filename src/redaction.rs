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

/// Auth scheme tokens that precede the actual credential when seen after `Authorization:`
/// (or standalone for `Bearer`/`Basic`).
const AUTH_SCHEME_TOKENS: &[&str] = &[
    "bearer", "basic", "token", "apikey", "api-key", "digest", "oauth",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingSecret {
    None,
    /// Expect a secret value after `<sensitive_key>:` or `<sensitive_key>=`.
    KeyValue {
        is_authorization: bool,
    },
    /// Expect the credential token immediately after an auth scheme (`Bearer`, `Basic`, etc.).
    AuthCredential,
}

/// Redact likely credentials, bearer tokens, and secret assignments from `input`.
///
/// Oversized inputs are safely truncated at a UTF-8 boundary with an ellipsis marker before
/// redaction so error and `Debug` formatters remain strictly bounded (`CS-37`).
pub fn redact_sensitive_text(input: &str) -> String {
    let bounded = truncate_utf8_boundary(input, MAX_REDACTION_SCAN_BYTES);
    let mut output = String::with_capacity(bounded.len());
    let mut pos = 0usize;
    let mut pending = PendingSecret::None;

    while let Some(rest) = bounded.get(pos..) {
        let Some(first_ch) = rest.chars().next() else {
            break;
        };

        if first_ch.is_whitespace() {
            let ws_len = rest
                .char_indices()
                .find(|&(_, ch)| !ch.is_whitespace())
                .map_or(rest.len(), |(idx, _)| idx);
            output.push_str(rest.get(..ws_len).unwrap_or(""));
            pos = pos.saturating_add(ws_len);
            continue;
        }

        if rest.starts_with(REDACTED_PLACEHOLDER) {
            output.push_str(REDACTED_PLACEHOLDER);
            pos = pos.saturating_add(REDACTED_PLACEHOLDER.len());
            pending = PendingSecret::None;
            continue;
        }

        if pending != PendingSecret::None {
            pos = consume_pending_secret(rest, first_ch, pos, &mut pending, &mut output);
            continue;
        }

        if rest.starts_with("\\\"") {
            if let Some((matched_len, key_inner)) = match_escaped_quoted_key(rest) {
                output.push_str(rest.get(..matched_len).unwrap_or(""));
                pos = pos.saturating_add(matched_len);
                let normalized = key_inner.trim().to_ascii_lowercase();
                if is_sensitive_key(&normalized) {
                    pending = PendingSecret::KeyValue {
                        is_authorization: is_authorization_key(&normalized),
                    };
                }
                continue;
            }
            output.push_str("\\\"");
            pos = pos.saturating_add(2);
            continue;
        }

        if first_ch == '"' || first_ch == '\'' {
            if let Some((matched_len, key_inner)) = match_quoted_key(rest, first_ch) {
                output.push_str(rest.get(..matched_len).unwrap_or(""));
                pos = pos.saturating_add(matched_len);
                let normalized = key_inner.trim().to_ascii_lowercase();
                if is_sensitive_key(&normalized) {
                    pending = PendingSecret::KeyValue {
                        is_authorization: is_authorization_key(&normalized),
                    };
                }
                continue;
            }
            output.push(first_ch);
            pos = pos.saturating_add(first_ch.len_utf8());
            continue;
        }

        if is_structural_delimiter(first_ch) {
            output.push(first_ch);
            pos = pos.saturating_add(first_ch.len_utf8());
            continue;
        }

        let word_len = rest
            .char_indices()
            .find(|&(_, ch)| ch.is_whitespace() || is_word_delimiter(ch))
            .map_or(rest.len(), |(idx, _)| idx);
        if word_len == 0 {
            output.push(first_ch);
            pos = pos.saturating_add(first_ch.len_utf8());
            continue;
        }
        let word = rest.get(..word_len).unwrap_or("");
        let word_lower = word.to_ascii_lowercase();

        if is_sensitive_key(&word_lower) {
            if let Some(sep_advance) = match_key_separator(rest.get(word_len..).unwrap_or("")) {
                let total_len = word_len.saturating_add(sep_advance);
                output.push_str(rest.get(..total_len).unwrap_or(""));
                pos = pos.saturating_add(total_len);
                pending = PendingSecret::KeyValue {
                    is_authorization: is_authorization_key(&word_lower),
                };
                continue;
            }
        }

        if word_lower == "bearer" || word_lower == "basic" {
            let advance = match_key_separator(rest.get(word_len..).unwrap_or(""))
                .map_or(word_len, |sep_len| word_len.saturating_add(sep_len));
            output.push_str(rest.get(..advance).unwrap_or(""));
            pos = pos.saturating_add(advance);
            pending = PendingSecret::AuthCredential;
            continue;
        }

        if has_secret_prefix(word) {
            output.push_str(REDACTED_PLACEHOLDER);
        } else {
            output.push_str(word);
        }
        pos = pos.saturating_add(word_len);
    }

    if bounded.len() < input.len() {
        output.push_str("...[truncated]");
    }
    output
}

fn consume_pending_secret(
    rest: &str,
    first_ch: char,
    pos: usize,
    pending: &mut PendingSecret,
    output: &mut String,
) -> usize {
    if matches!(first_ch, ',' | ';' | '&' | '}' | ']' | ')' | '{') {
        output.push(first_ch);
        *pending = PendingSecret::None;
        return pos.saturating_add(first_ch.len_utf8());
    }

    if matches!(first_ch, '[' | '(' | '`') {
        output.push(first_ch);
        return pos.saturating_add(first_ch.len_utf8());
    }

    if rest.starts_with("\\\"") {
        let (raw_len, inner, closed) = scan_escaped_quoted_literal(rest);
        if is_auth_scheme_for_pending(inner.trim(), *pending) {
            output.push_str(rest.get(..raw_len).unwrap_or(""));
            *pending = PendingSecret::AuthCredential;
        } else {
            output.push_str("\\\"");
            output.push_str(REDACTED_PLACEHOLDER);
            if closed {
                output.push_str("\\\"");
            }
            *pending = PendingSecret::None;
        }
        return pos.saturating_add(raw_len);
    }

    if first_ch == '"' || first_ch == '\'' {
        let (raw_len, inner, closed) = scan_quoted_literal(rest, first_ch);
        if is_auth_scheme_for_pending(inner.trim(), *pending) {
            output.push_str(rest.get(..raw_len).unwrap_or(""));
            *pending = PendingSecret::AuthCredential;
        } else {
            output.push(first_ch);
            output.push_str(REDACTED_PLACEHOLDER);
            if closed {
                output.push(first_ch);
            }
            *pending = PendingSecret::None;
        }
        return pos.saturating_add(raw_len);
    }

    let val_len = rest
        .char_indices()
        .find(|&(_, ch)| {
            ch.is_whitespace() || matches!(ch, ',' | ';' | '&' | '}' | ']' | ')' | '"' | '\'' | '`')
        })
        .map_or(rest.len(), |(idx, _)| idx);
    let val = rest.get(..val_len).unwrap_or("");
    if is_auth_scheme_for_pending(val, *pending) {
        output.push_str(val);
        *pending = PendingSecret::AuthCredential;
    } else {
        output.push_str(REDACTED_PLACEHOLDER);
        *pending = PendingSecret::None;
    }
    pos.saturating_add(val_len)
}

const fn is_structural_delimiter(ch: char) -> bool {
    matches!(
        ch,
        '{' | '}' | '[' | ']' | '(' | ')' | ',' | ';' | '&' | '?' | ':' | '=' | '`' | '\\' | '/'
    )
}

const fn is_word_delimiter(ch: char) -> bool {
    is_structural_delimiter(ch) || matches!(ch, '"' | '\'')
}

fn match_key_separator(after_key: &str) -> Option<usize> {
    let ws_len = after_key
        .char_indices()
        .find(|&(_, ch)| ch != ' ' && ch != '\t')
        .map_or(after_key.len(), |(idx, _)| idx);
    let sep = after_key.get(ws_len..)?.chars().next()?;
    if sep == ':' || sep == '=' {
        Some(ws_len.saturating_add(1))
    } else {
        None
    }
}

fn match_quoted_key(rest: &str, quote: char) -> Option<(usize, &str)> {
    let (raw_len, inner, closed) = scan_quoted_literal(rest, quote);
    if !closed || inner.contains('\n') || inner.contains('\r') {
        return None;
    }
    let sep_len = match_key_separator(rest.get(raw_len..)?)?;
    Some((raw_len.saturating_add(sep_len), inner))
}

fn match_escaped_quoted_key(rest: &str) -> Option<(usize, &str)> {
    let (raw_len, inner, closed) = scan_escaped_quoted_literal(rest);
    if !closed || inner.contains('\n') || inner.contains('\r') {
        return None;
    }
    let sep_len = match_key_separator(rest.get(raw_len..)?)?;
    Some((raw_len.saturating_add(sep_len), inner))
}

fn scan_quoted_literal(rest: &str, quote: char) -> (usize, &str, bool) {
    let quote_len = quote.len_utf8();
    let after_open = rest.get(quote_len..).unwrap_or("");
    let mut escaped = false;
    for (rel_idx, ch) in after_open.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == quote {
            let inner = after_open.get(..rel_idx).unwrap_or("");
            let total_len = quote_len.saturating_add(rel_idx).saturating_add(quote_len);
            return (total_len, inner, true);
        }
    }
    (rest.len(), after_open, false)
}

fn scan_escaped_quoted_literal(rest: &str) -> (usize, &str, bool) {
    let after_open = rest.get(2..).unwrap_or("");
    if let Some(rel_idx) = after_open.find("\\\"") {
        let inner = after_open.get(..rel_idx).unwrap_or("");
        let total_len = 2usize.saturating_add(rel_idx).saturating_add(2);
        return (total_len, inner, true);
    }
    (rest.len(), after_open, false)
}

fn is_auth_scheme_for_pending(token: &str, pending: PendingSecret) -> bool {
    let lower = token.to_ascii_lowercase();
    match pending {
        PendingSecret::KeyValue {
            is_authorization: true,
        } => AUTH_SCHEME_TOKENS.contains(&lower.as_str()),
        PendingSecret::KeyValue {
            is_authorization: false,
        } => matches!(lower.as_str(), "bearer" | "basic"),
        PendingSecret::None | PendingSecret::AuthCredential => false,
    }
}

fn is_authorization_key(candidate: &str) -> bool {
    candidate == "authorization" || candidate.ends_with("authorization")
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

fn is_sensitive_key(candidate: &str) -> bool {
    candidate == "bearer"
        || SENSITIVE_KEY_NAMES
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
    fn redacts_non_prefixed_authorization_bearer_and_basic_credentials() {
        let bearer = redact_sensitive_text("Authorization: Bearer opaque-jwt-xyz.123.456");
        assert_eq!(bearer, "Authorization: Bearer [REDACTED]");
        assert_eq!(redact_sensitive_text(&bearer), bearer);

        let basic = redact_sensitive_text("Authorization: Basic dXNlcjpwYXNz==");
        assert_eq!(basic, "Authorization: Basic [REDACTED]");
        assert_eq!(redact_sensitive_text(&basic), basic);

        let token_scheme = redact_sensitive_text("Authorization: Token opaque-drf-credential");
        assert_eq!(token_scheme, "Authorization: Token [REDACTED]");

        let no_space = redact_sensitive_text("Authorization:Bearer opaque-no-space");
        assert_eq!(no_space, "Authorization:Bearer [REDACTED]");
    }

    #[test]
    fn redacts_pretty_printed_and_compact_quoted_json_secrets() {
        let pretty = "{\n  \"api_key\": \"my-raw-secret\",\n  \"token\": \"tok-opaque-99\",\n  \"authorization\": \"Bearer opaque-in-json\",\n  \"safe\": \"visible\"\n}";
        let clean = redact_sensitive_text(pretty);
        assert!(!clean.contains("my-raw-secret"));
        assert!(!clean.contains("tok-opaque-99"));
        assert!(!clean.contains("opaque-in-json"));
        assert!(clean.contains("\"safe\": \"visible\""));
        assert_eq!(redact_sensitive_text(&clean), clean);

        let inline = "{\"token\": \"secret-inline\", \"nested\": {\"password\": \"hunter2\"}}";
        let clean_inline = redact_sensitive_text(inline);
        assert!(!clean_inline.contains("secret-inline"));
        assert!(!clean_inline.contains("hunter2"));
        assert_eq!(redact_sensitive_text(&clean_inline), clean_inline);

        let escaped = "{\\\"api_key\\\": \\\"escaped-secret\\\"}";
        let clean_escaped = redact_sensitive_text(escaped);
        assert!(!clean_escaped.contains("escaped-secret"));
        assert!(clean_escaped.contains(REDACTED_PLACEHOLDER));
    }

    #[test]
    fn preserves_ordinary_diagnostic_text() {
        let raw = "Advisor review budget reached limit 4 for slug code-review";
        assert_eq!(redact_sensitive_text(raw), raw);
    }

    #[test]
    fn handles_backslashes_and_windows_paths_without_stalling() {
        assert_eq!(redact_sensitive_text(r"skill\SKILL.md"), r"skill\SKILL.md");
        assert_eq!(
            redact_sensitive_text("managed-skills/my-skill/SKILL.md"),
            "managed-skills/my-skill/SKILL.md"
        );
        let win_secret = redact_sensitive_text(r"C:\Users\dev\token=raw-win-secret");
        assert!(!win_secret.contains("raw-win-secret"));
        assert!(win_secret.contains(REDACTED_PLACEHOLDER));

        let unix_path_secret = redact_sensitive_text("../sk-proj-escapeSecretValue12345/SKILL.md");
        assert_eq!(unix_path_secret, "../[REDACTED]/SKILL.md");

        let ghp_path_secret = redact_sensitive_text("bad/ghp_invalidPathSecret123456");
        assert_eq!(ghp_path_secret, "bad/[REDACTED]");

        let escaped_nl =
            redact_sensitive_text(r"line1\nAuthorization: Bearer secret-after-backslash");
        assert!(!escaped_nl.contains("secret-after-backslash"));
        assert!(escaped_nl.contains(REDACTED_PLACEHOLDER));
    }
}
