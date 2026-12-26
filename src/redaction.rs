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
    "client_secret",
    "client-secret",
    "signing_secret",
    "signing-secret",
    "access_token",
    "access-token",
    "refresh_token",
    "refresh-token",
    "auth_token",
    "auth-token",
    "token",
    "password",
    "passwd",
    "passphrase",
    "authorization",
    "x-api-key",
    "private_key",
    "private-key",
    "cookie",
    "set-cookie",
    "set_cookie",
];

/// Maximum input bytes scanned by [`redact_sensitive_text`] to bound latency (`CS-37`).
const MAX_REDACTION_SCAN_BYTES: usize = 128 * 1024;

/// Maximum URI scheme length scanned for URL userinfo credentials.
const MAX_URL_SCHEME_LEN: usize = 32;

/// Single-token auth scheme names preserved ahead of their redacted credential token.
const SINGLE_TOKEN_AUTH_SCHEMES: &[&str] = &[
    "bearer",
    "basic",
    "token",
    "apikey",
    "api-key",
    "bot",
    "ssws",
    "dpop",
    "negotiate",
    "ntlm",
    "pat",
    "jwt",
    "vapid",
    "gnap",
];

/// Parameterized HTTP auth scheme names followed by comma-separated `key=value` auth-params.
const PARAM_AUTH_SCHEMES: &[&str] = &[
    "digest",
    "oauth",
    "aws4-hmac-sha256",
    "hawk",
    "hmac",
    "signature",
    "scram-sha-256",
    "scram-sha-1",
    "hoba",
    "mutual",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingSecret {
    None,
    /// Expect a secret value after `<sensitive_key>:` or `<sensitive_key>=`.
    KeyValue {
        is_authorization: bool,
        is_cookie: bool,
    },
    /// Expect a single credential token (or auth-params) after a single-token auth scheme.
    AuthCredential,
    /// Expect a comma-separated `key=value` auth-param list after a parameterized auth scheme.
    AuthParams,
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
                        is_cookie: is_cookie_key(&normalized),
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
                        is_cookie: is_cookie_key(&normalized),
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

        if is_scheme_boundary(bounded, pos) {
            if let Some((prefix_len, secret_len)) = match_url_userinfo(rest) {
                output.push_str(rest.get(..prefix_len).unwrap_or(""));
                output.push_str(REDACTED_PLACEHOLDER);
                pos = pos.saturating_add(prefix_len).saturating_add(secret_len);
                continue;
            }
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
                    is_cookie: is_cookie_key(&word_lower),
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
        if let Some(next_pending) = auth_scheme_next_pending(inner.trim(), *pending) {
            output.push_str(rest.get(..raw_len).unwrap_or(""));
            *pending = next_pending;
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
        if let Some(next_pending) = auth_scheme_next_pending(inner.trim(), *pending) {
            output.push_str(rest.get(..raw_len).unwrap_or(""));
            *pending = next_pending;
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

    if *pending == PendingSecret::AuthParams {
        let consumed = consume_auth_params(rest);
        output.push_str(REDACTED_PLACEHOLDER);
        *pending = PendingSecret::None;
        return pos.saturating_add(consumed);
    }

    if matches!(
        *pending,
        PendingSecret::KeyValue {
            is_cookie: true,
            ..
        }
    ) {
        let consumed = consume_cookie_header_value(rest);
        output.push_str(REDACTED_PLACEHOLDER);
        *pending = PendingSecret::None;
        return pos.saturating_add(consumed);
    }

    if *pending == PendingSecret::AuthCredential && starts_with_auth_param(rest) {
        let consumed = consume_auth_params(rest);
        output.push_str(REDACTED_PLACEHOLDER);
        *pending = PendingSecret::None;
        return pos.saturating_add(consumed);
    }

    let val_len = rest
        .char_indices()
        .find(|&(_, ch)| {
            ch.is_whitespace() || matches!(ch, ',' | ';' | '&' | '}' | ']' | ')' | '"' | '\'' | '`')
        })
        .map_or(rest.len(), |(idx, _)| idx);
    let val = rest.get(..val_len).unwrap_or("");
    if let Some(next_pending) = auth_scheme_next_pending(val, *pending) {
        output.push_str(val);
        *pending = next_pending;
        return pos.saturating_add(val_len);
    }

    if matches!(
        *pending,
        PendingSecret::KeyValue {
            is_authorization: true,
            ..
        }
    ) {
        let total = consume_unknown_authorization_value(rest, val_len);
        output.push_str(REDACTED_PLACEHOLDER);
        *pending = PendingSecret::None;
        return pos.saturating_add(total);
    }

    output.push_str(REDACTED_PLACEHOLDER);
    *pending = PendingSecret::None;
    pos.saturating_add(val_len)
}

fn consume_unknown_authorization_value(rest: &str, first_len: usize) -> usize {
    let after_first = rest.get(first_len..).unwrap_or("");
    let hws_len = after_first
        .bytes()
        .take_while(|byte| *byte == b' ' || *byte == b'\t')
        .count();
    if hws_len == 0 {
        return first_len;
    }
    let tail = after_first.get(hws_len..).unwrap_or("");
    let Some(next_ch) = tail.chars().next() else {
        return first_len;
    };
    if matches!(
        next_ch,
        '\r' | '\n' | ',' | ';' | '&' | '}' | ']' | ')' | '{' | '[' | '('
    ) {
        return first_len;
    }
    let extra = if tail.starts_with("\\\"") {
        scan_escaped_quoted_literal(tail).0
    } else if next_ch == '"' || next_ch == '\'' {
        scan_quoted_literal(tail, next_ch).0
    } else if tail.starts_with(REDACTED_PLACEHOLDER) {
        REDACTED_PLACEHOLDER.len()
    } else if starts_with_auth_param(tail) {
        consume_auth_params(tail)
    } else {
        // Consume a single bare credential token following an unrecognized auth scheme
        // (e.g. `Authorization: CustomScheme supersecret9876`) unless it begins a `Key:` header.
        let tok_len = tail
            .char_indices()
            .find(|&(_, ch)| {
                ch.is_whitespace()
                    || matches!(ch, ',' | ';' | '&' | '}' | ']' | ')' | '"' | '\'' | '`')
            })
            .map_or(tail.len(), |(idx, _)| idx);
        let tok = tail.get(..tok_len).unwrap_or("");
        if tok.ends_with(':') {
            return first_len;
        }
        tok_len
    };
    first_len.saturating_add(hws_len).saturating_add(extra)
}

fn starts_with_auth_param(rest: &str) -> bool {
    let key_len = rest
        .bytes()
        .take_while(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        .count();
    key_len > 0 && rest.as_bytes().get(key_len) == Some(&b'=')
}

fn consume_single_auth_param(rest: &str) -> usize {
    let key_len = rest
        .bytes()
        .take_while(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        .count();
    if key_len > 0 && rest.as_bytes().get(key_len) == Some(&b'=') {
        let after_eq = key_len.saturating_add(1);
        let val_tail = rest.get(after_eq..).unwrap_or("");
        let val_len = if val_tail.starts_with("\\\"") {
            scan_escaped_quoted_literal(val_tail).0
        } else if let Some(quote) = val_tail
            .chars()
            .next()
            .filter(|ch| *ch == '"' || *ch == '\'')
        {
            scan_quoted_literal(val_tail, quote).0
        } else {
            val_tail
                .char_indices()
                .find(|&(_, ch)| {
                    ch.is_whitespace() || matches!(ch, ',' | '}' | ']' | ')' | '"' | '\'' | '`')
                })
                .map_or(val_tail.len(), |(idx, _)| idx)
        };
        return after_eq.saturating_add(val_len);
    }
    rest.char_indices()
        .find(|&(_, ch)| {
            ch.is_whitespace() || matches!(ch, ',' | ';' | '&' | '}' | ']' | ')' | '"' | '\'' | '`')
        })
        .map_or(rest.len(), |(idx, _)| idx)
}

fn consume_auth_params(rest: &str) -> usize {
    let mut cursor = consume_single_auth_param(rest);
    if cursor == 0 {
        return rest.chars().next().map_or(0, char::len_utf8);
    }
    while let Some(tail) = rest.get(cursor..) {
        let ws_before = tail
            .bytes()
            .take_while(|byte| *byte == b' ' || *byte == b'\t')
            .count();
        let after_ws = tail.get(ws_before..).unwrap_or("");
        if !after_ws.starts_with(',') {
            break;
        }
        let after_comma = after_ws.get(1..).unwrap_or("");
        let ws_after = after_comma
            .bytes()
            .take_while(|byte| *byte == b' ' || *byte == b'\t')
            .count();
        let next_item = after_comma.get(ws_after..).unwrap_or("");
        if next_item.is_empty()
            || next_item.starts_with(['\r', '\n', '}', ']', ')'])
            || !starts_with_auth_param(next_item)
        {
            break;
        }
        let item_len = consume_single_auth_param(next_item);
        if item_len == 0 {
            break;
        }
        cursor = cursor
            .saturating_add(ws_before)
            .saturating_add(1)
            .saturating_add(ws_after)
            .saturating_add(item_len);
    }
    cursor
}

fn consume_single_cookie_segment(segment: &str) -> usize {
    if segment.starts_with("\\\"") {
        return scan_escaped_quoted_literal(segment).0;
    }
    if let Some(quote) = segment
        .chars()
        .next()
        .filter(|ch| *ch == '"' || *ch == '\'')
    {
        return scan_quoted_literal(segment, quote).0;
    }
    let name_len = segment
        .bytes()
        .take_while(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'-' | b'_'
                        | b'.'
                        | b'!'
                        | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'*'
                        | b'+'
                        | b'^'
                        | b'|'
                        | b'~'
                )
        })
        .count();
    if name_len > 0 && segment.as_bytes().get(name_len) == Some(&b'=') {
        let after_eq = name_len.saturating_add(1);
        let val_tail = segment.get(after_eq..).unwrap_or("");
        let val_len = if val_tail.starts_with("\\\"") {
            scan_escaped_quoted_literal(val_tail).0
        } else if let Some(quote) = val_tail
            .chars()
            .next()
            .filter(|ch| *ch == '"' || *ch == '\'')
        {
            scan_quoted_literal(val_tail, quote).0
        } else {
            val_tail
                .char_indices()
                .find(|&(_, ch)| {
                    ch.is_whitespace()
                        || matches!(ch, ',' | ';' | '&' | '}' | ']' | ')' | '"' | '\'' | '`')
                })
                .map_or(val_tail.len(), |(idx, _)| idx)
        };
        return after_eq.saturating_add(val_len);
    }
    segment
        .char_indices()
        .find(|&(_, ch)| {
            ch.is_whitespace() || matches!(ch, ',' | ';' | '&' | '}' | ']' | ')' | '"' | '\'' | '`')
        })
        .map_or(segment.len(), |(idx, _)| idx)
}

fn consume_cookie_header_value(rest: &str) -> usize {
    let mut cursor = consume_single_cookie_segment(rest);
    if cursor == 0 {
        return rest.chars().next().map_or(0, char::len_utf8);
    }
    while let Some(tail) = rest.get(cursor..) {
        let ws_before = tail
            .bytes()
            .take_while(|byte| *byte == b' ' || *byte == b'\t')
            .count();
        let after_ws = tail.get(ws_before..).unwrap_or("");
        if !after_ws.starts_with(';') {
            break;
        }
        let after_semi = after_ws.get(1..).unwrap_or("");
        let ws_after = after_semi
            .bytes()
            .take_while(|byte| *byte == b' ' || *byte == b'\t')
            .count();
        let next_item = after_semi.get(ws_after..).unwrap_or("");
        if next_item.is_empty() || next_item.starts_with(['\r', '\n', '}', ']', ')']) {
            break;
        }
        let seg_len = consume_single_cookie_segment(next_item);
        if seg_len == 0 {
            break;
        }
        cursor = cursor
            .saturating_add(ws_before)
            .saturating_add(1)
            .saturating_add(ws_after)
            .saturating_add(seg_len);
    }
    cursor
}

fn is_scheme_boundary(input: &str, byte_index: usize) -> bool {
    if byte_index == 0 {
        return true;
    }
    let Some(before) = input.get(..byte_index) else {
        return true;
    };
    before
        .chars()
        .next_back()
        .is_none_or(|prev| !prev.is_ascii_alphanumeric() && !matches!(prev, '+' | '-' | '.'))
}

fn match_url_userinfo(tail: &str) -> Option<(usize, usize)> {
    let bytes = tail.as_bytes();
    if !bytes.first().is_some_and(u8::is_ascii_alphabetic) {
        return None;
    }
    let scheme_len = bytes
        .iter()
        .take(MAX_URL_SCHEME_LEN)
        .take_while(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
        .count();
    let scheme_end = scheme_len.saturating_add(3);
    if tail.get(scheme_len..scheme_end) != Some("://") {
        return None;
    }
    let authority_tail = tail.get(scheme_end..)?;
    let authority_len = authority_tail
        .bytes()
        .take_while(|byte| {
            !matches!(
                byte,
                b'/' | b'?'
                    | b'#'
                    | b' '
                    | b'\t'
                    | b'\r'
                    | b'\n'
                    | b'"'
                    | b'\''
                    | b','
                    | b';'
                    | b')'
                    | b']'
                    | b'}'
                    | b'<'
                    | b'>'
                    | b'\\'
            )
        })
        .count();
    let authority = authority_tail.get(..authority_len)?;
    let at_pos = authority.rfind('@')?;
    let userinfo = authority.get(..at_pos)?;
    let colon_pos = userinfo.find(':')?;
    let password = userinfo.get(colon_pos.saturating_add(1)..)?;
    if password.is_empty() || password == REDACTED_PLACEHOLDER {
        return None;
    }
    let prefix_len = scheme_end.saturating_add(colon_pos).saturating_add(1);
    Some((prefix_len, password.len()))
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

fn auth_scheme_next_pending(token: &str, pending: PendingSecret) -> Option<PendingSecret> {
    let lower = token.to_ascii_lowercase();
    match pending {
        PendingSecret::KeyValue {
            is_authorization: true,
            ..
        } => {
            if SINGLE_TOKEN_AUTH_SCHEMES.contains(&lower.as_str()) {
                Some(PendingSecret::AuthCredential)
            } else if PARAM_AUTH_SCHEMES.contains(&lower.as_str()) {
                Some(PendingSecret::AuthParams)
            } else {
                None
            }
        }
        PendingSecret::KeyValue {
            is_authorization: false,
            is_cookie: false,
        } if matches!(lower.as_str(), "bearer" | "basic") => Some(PendingSecret::AuthCredential),
        PendingSecret::KeyValue { .. }
        | PendingSecret::None
        | PendingSecret::AuthCredential
        | PendingSecret::AuthParams => None,
    }
}

fn is_authorization_key(candidate: &str) -> bool {
    candidate == "authorization" || candidate.ends_with("authorization")
}

fn is_cookie_key(candidate: &str) -> bool {
    candidate == "cookie"
        || candidate == "set-cookie"
        || candidate == "set_cookie"
        || candidate.ends_with("cookie")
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

    #[test]
    fn redacts_custom_and_parameterized_auth_headers_urls_and_cookies() {
        let custom = redact_sensitive_text("Authorization: CustomScheme supersecret9876");
        assert!(!custom.contains("supersecret9876"));
        assert_eq!(custom, "Authorization: [REDACTED]");
        assert_eq!(redact_sensitive_text(&custom), custom);

        let bot = redact_sensitive_text("Authorization: Bot bot-secret-token-999");
        assert_eq!(bot, "Authorization: Bot [REDACTED]");
        assert_eq!(redact_sensitive_text(&bot), bot);

        let digest = redact_sensitive_text(
            r#"Authorization: Digest username="Mufasa", realm="testrealm@host.com", nonce="dcd98b71", response="6629fae49393""#,
        );
        for leaked in ["Mufasa", "dcd98b71", "6629fae49393"] {
            assert!(!digest.contains(leaked), "leaked `{leaked}` in: {digest}");
        }
        assert_eq!(digest, "Authorization: Digest [REDACTED]");
        assert_eq!(redact_sensitive_text(&digest), digest);

        let oauth = redact_sensitive_text(
            r#"Authorization: OAuth oauth_consumer_key="ck123", oauth_signature="oauth_sig_secret""#,
        );
        assert!(!oauth.contains("ck123"));
        assert!(!oauth.contains("oauth_sig_secret"));
        assert_eq!(oauth, "Authorization: OAuth [REDACTED]");
        assert_eq!(redact_sensitive_text(&oauth), oauth);

        let sigv4 = redact_sensitive_text(
            "Authorization: AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20260101/us-east-1/s3/aws4_request, SignedHeaders=host;x-amz-date, Signature=fe5f80f77d5fa3",
        );
        for leaked in ["AKIAIOSFODNN7EXAMPLE", "fe5f80f77d5fa3"] {
            assert!(!sigv4.contains(leaked), "leaked `{leaked}` in: {sigv4}");
        }
        assert_eq!(sigv4, "Authorization: AWS4-HMAC-SHA256 [REDACTED]");
        assert_eq!(redact_sensitive_text(&sigv4), sigv4);

        let url = redact_sensitive_text("https://alice:hunter2@api.example.com/v1");
        assert_eq!(url, "https://alice:[REDACTED]@api.example.com/v1");
        assert_eq!(redact_sensitive_text(&url), url);

        let json_urls = redact_sensitive_text(
            r#"{"endpoint":"https://api.example.com","proxy":"https://alice:hunter2@proxy.internal/v1"}"#,
        );
        assert!(!json_urls.contains("hunter2"));
        assert!(json_urls.contains("https://alice:[REDACTED]@proxy.internal/v1"));

        let cookie =
            redact_sensitive_text("Cookie: session_id=cookie_secret_999; csrf=csrf_tok_88");
        assert!(!cookie.contains("cookie_secret_999"));
        assert!(!cookie.contains("csrf_tok_88"));
        assert_eq!(cookie, "Cookie: [REDACTED]");
        assert_eq!(redact_sensitive_text(&cookie), cookie);

        let set_cookie =
            redact_sensitive_text("Set-Cookie: sid=set_cookie_secret_77; HttpOnly; Path=/");
        assert!(!set_cookie.contains("set_cookie_secret_77"));
        assert_eq!(set_cookie, "Set-Cookie: [REDACTED]");

        let quoted_cookie =
            redact_sensitive_text(r#"Cookie: session_id="supersecret123"; csrf=tok456"#);
        assert!(!quoted_cookie.contains("supersecret123"));
        assert!(!quoted_cookie.contains("tok456"));
        assert_eq!(quoted_cookie, "Cookie: [REDACTED]");
        assert_eq!(redact_sensitive_text(&quoted_cookie), quoted_cookie);

        let quoted_set_cookie =
            redact_sensitive_text(r#"Set-Cookie: sid="secret789"; HttpOnly; Path=/"#);
        assert!(!quoted_set_cookie.contains("secret789"));
        assert_eq!(quoted_set_cookie, "Set-Cookie: [REDACTED]");

        let quoted_semi_cookie = redact_sensitive_text(
            r#"Cookie: __Host-sid="sec;with;semi"; other='single_secret_99'"#,
        );
        assert!(!quoted_semi_cookie.contains("sec;with;semi"));
        assert!(!quoted_semi_cookie.contains("single_secret_99"));
        assert_eq!(quoted_semi_cookie, "Cookie: [REDACTED]");

        let extra_keys =
            redact_sensitive_text("passphrase=my_pass_phrase signing_secret=my_sig_sec_99");
        assert!(!extra_keys.contains("my_pass_phrase"));
        assert!(!extra_keys.contains("my_sig_sec_99"));
    }
}
