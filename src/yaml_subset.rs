//! Pure-Rust bounded YAML subset parser and canonical serializer (`WATCHDOG.yml` and
//! `SKILL.md` frontmatter).
//!
//! Enforces strict size, nesting depth, and node-count limits (`CS-37`), rejects tab
//! indentation, NUL bytes, and duplicate mapping keys fail-closed (`CS-34`), and never
//! echoes raw YAML line contents in error messages (`CS-54`).

#![cfg(any(feature = "advisor", feature = "autolearn"))]

use serde_json::{Map, Number, Value};

use crate::{error::AdvancedMiddlewareError, redaction::redact_sensitive_text};

/// Maximum YAML source document size accepted by the parser (256 KiB).
const MAX_YAML_BYTES: usize = 256 * 1024;

/// Maximum collection nesting depth to prevent stack exhaustion.
const MAX_YAML_DEPTH: usize = 32;

/// Maximum total parsed JSON/YAML nodes per document.
const MAX_YAML_NODES: usize = 4_096;

#[derive(Debug, Clone)]
struct RawLine {
    line_no: usize,
    indent: usize,
    raw_content: String,
    trimmed: String,
    is_blank: bool,
}

struct ParseState<'src> {
    source_name: &'src str,
    lines: Vec<RawLine>,
    pos: usize,
    node_count: usize,
}

impl<'src> ParseState<'src> {
    fn new(source_name: &'src str, src: &str) -> Result<Self, AdvancedMiddlewareError> {
        if src.len() > MAX_YAML_BYTES {
            return Err(AdvancedMiddlewareError::LimitExceeded {
                resource: "yaml_document_bytes",
                max: MAX_YAML_BYTES,
                actual: src.len(),
            });
        }
        if src.bytes().any(|byte| byte == 0) {
            return Err(AdvancedMiddlewareError::YamlParseError {
                source_name: source_name.to_owned(),
                line: None,
                reason: "NUL byte is not permitted in YAML".to_owned(),
            });
        }

        let stripped = src.strip_prefix('\u{feff}').unwrap_or(src);
        let normalized = stripped.replace("\r\n", "\n").replace('\r', "\n");
        let mut lines = Vec::new();

        for (zero_idx, raw_line) in normalized.split('\n').enumerate() {
            let line_no = zero_idx.saturating_add(1);
            let leading_spaces = raw_line.bytes().take_while(|byte| *byte == b' ').count();
            let after_spaces = raw_line.get(leading_spaces..).unwrap_or("");
            if after_spaces.starts_with('\t') {
                return Err(AdvancedMiddlewareError::YamlParseError {
                    source_name: source_name.to_owned(),
                    line: Some(line_no),
                    reason: "tab indentation is not permitted".to_owned(),
                });
            }
            let without_comment = strip_unquoted_comment(after_spaces);
            let trimmed = without_comment.trim_end().to_owned();
            let is_blank = trimmed.is_empty();
            lines.push(RawLine {
                line_no,
                indent: leading_spaces,
                raw_content: raw_line.to_owned(),
                trimmed,
                is_blank,
            });
        }

        Ok(Self {
            source_name,
            lines,
            pos: 0,
            node_count: 0,
        })
    }

    fn err(&self, line: Option<usize>, reason: impl Into<String>) -> AdvancedMiddlewareError {
        AdvancedMiddlewareError::YamlParseError {
            source_name: self.source_name.to_owned(),
            line,
            reason: reason.into(),
        }
    }

    fn bump_nodes(&mut self, line: Option<usize>) -> Result<(), AdvancedMiddlewareError> {
        self.node_count = self.node_count.saturating_add(1);
        if self.node_count > MAX_YAML_NODES {
            return Err(self.err(
                line,
                format!("document exceeds maximum node count {MAX_YAML_NODES}"),
            ));
        }
        Ok(())
    }

    fn skip_ignorable(&mut self) {
        while let Some(line) = self.lines.get(self.pos) {
            if line.is_blank
                || (line.indent == 0 && (line.trimmed == "---" || line.trimmed == "..."))
            {
                self.pos = self.pos.saturating_add(1);
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<&RawLine> {
        self.lines.get(self.pos)
    }

    fn parse_block(
        &mut self,
        expected_indent: usize,
        depth: usize,
    ) -> Result<Value, AdvancedMiddlewareError> {
        if depth > MAX_YAML_DEPTH {
            let line = self.peek().map(|entry| entry.line_no);
            return Err(self.err(
                line,
                format!("nesting depth exceeds maximum {MAX_YAML_DEPTH}"),
            ));
        }
        self.skip_ignorable();
        let Some(first) = self.peek().cloned() else {
            return Ok(Value::Object(Map::new()));
        };
        if first.indent < expected_indent {
            return Ok(Value::Null);
        }
        if is_sequence_item(&first.trimmed) {
            self.parse_sequence(first.indent, depth)
        } else if split_mapping_entry(&first.trimmed).is_some() {
            self.parse_mapping(first.indent, depth)
        } else {
            self.pos = self.pos.saturating_add(1);
            self.parse_scalar_or_flow(&first.trimmed, first.line_no, depth)
        }
    }

    fn parse_sequence(
        &mut self,
        seq_indent: usize,
        depth: usize,
    ) -> Result<Value, AdvancedMiddlewareError> {
        self.bump_nodes(self.peek().map(|entry| entry.line_no))?;
        let mut items = Vec::new();
        loop {
            self.skip_ignorable();
            let Some(line) = self.peek().cloned() else {
                break;
            };
            if line.indent < seq_indent || !is_sequence_item(&line.trimmed) {
                break;
            }
            if line.indent > seq_indent {
                return Err(self.err(
                    Some(line.line_no),
                    "unexpected extra indentation inside sequence",
                ));
            }
            self.pos = self.pos.saturating_add(1);
            let rest = line
                .trimmed
                .strip_prefix('-')
                .unwrap_or("")
                .trim_start_matches(' ');

            if rest.is_empty() {
                self.skip_ignorable();
                if let Some(next) = self.peek() {
                    if next.indent > seq_indent {
                        let next_indent = next.indent;
                        let item = self.parse_block(next_indent, depth.saturating_add(1))?;
                        items.push(item);
                    } else {
                        self.bump_nodes(Some(line.line_no))?;
                        items.push(Value::Null);
                    }
                } else {
                    self.bump_nodes(Some(line.line_no))?;
                    items.push(Value::Null);
                }
                continue;
            }

            if let Some((key, val_part)) = split_mapping_entry(rest) {
                let item_indent = seq_indent.saturating_add(2);
                let mut map = Map::new();
                let key_name = unquote_key(key, self.source_name, line.line_no)?;
                let value = self.parse_mapping_value(val_part, item_indent, line.line_no, depth)?;
                map.insert(key_name, value);
                self.parse_mapping_entries(&mut map, item_indent, depth)?;
                self.bump_nodes(Some(line.line_no))?;
                items.push(Value::Object(map));
            } else if is_block_scalar_header(rest) {
                let text = self.parse_block_scalar(rest, seq_indent, line.line_no)?;
                self.bump_nodes(Some(line.line_no))?;
                items.push(Value::String(text));
            } else {
                let val = self.parse_scalar_or_flow(rest, line.line_no, depth.saturating_add(1))?;
                items.push(val);
            }
        }
        Ok(Value::Array(items))
    }

    fn parse_mapping(
        &mut self,
        map_indent: usize,
        depth: usize,
    ) -> Result<Value, AdvancedMiddlewareError> {
        self.bump_nodes(self.peek().map(|entry| entry.line_no))?;
        let mut map = Map::new();
        self.parse_mapping_entries(&mut map, map_indent, depth)?;
        Ok(Value::Object(map))
    }

    fn parse_mapping_entries(
        &mut self,
        map: &mut Map<String, Value>,
        map_indent: usize,
        depth: usize,
    ) -> Result<(), AdvancedMiddlewareError> {
        loop {
            self.skip_ignorable();
            let Some(line) = self.peek().cloned() else {
                break;
            };
            if line.indent < map_indent {
                break;
            }
            if line.indent > map_indent {
                return Err(self.err(Some(line.line_no), "unexpected indentation inside mapping"));
            }
            if is_sequence_item(&line.trimmed) {
                break;
            }
            let Some((raw_key, raw_val)) = split_mapping_entry(&line.trimmed) else {
                return Err(self.err(Some(line.line_no), "expected `key: value` mapping entry"));
            };
            self.pos = self.pos.saturating_add(1);
            let key = unquote_key(raw_key, self.source_name, line.line_no)?;
            if map.contains_key(&key) {
                return Err(self.err(
                    Some(line.line_no),
                    format!(
                        "duplicate mapping key `{}` is not permitted",
                        redact_sensitive_text(&key)
                    ),
                ));
            }
            let value = self.parse_mapping_value(raw_val, map_indent, line.line_no, depth)?;
            map.insert(key, value);
        }
        Ok(())
    }

    fn parse_mapping_value(
        &mut self,
        raw_val: &str,
        parent_indent: usize,
        line_no: usize,
        depth: usize,
    ) -> Result<Value, AdvancedMiddlewareError> {
        let trimmed_val = raw_val.trim();
        if trimmed_val.is_empty() {
            self.skip_ignorable();
            if let Some(next) = self.peek() {
                if next.indent > parent_indent
                    || (next.indent == parent_indent && is_sequence_item(&next.trimmed))
                {
                    let next_indent = next.indent;
                    return self.parse_block(next_indent, depth.saturating_add(1));
                }
            }
            self.bump_nodes(Some(line_no))?;
            return Ok(Value::Null);
        }

        if is_block_scalar_header(trimmed_val) {
            let text = self.parse_block_scalar(trimmed_val, parent_indent, line_no)?;
            self.bump_nodes(Some(line_no))?;
            return Ok(Value::String(text));
        }

        self.parse_scalar_or_flow(trimmed_val, line_no, depth.saturating_add(1))
    }

    fn parse_scalar_or_flow(
        &mut self,
        raw: &str,
        line_no: usize,
        depth: usize,
    ) -> Result<Value, AdvancedMiddlewareError> {
        if depth > MAX_YAML_DEPTH {
            return Err(self.err(
                Some(line_no),
                format!("flow nesting depth exceeds maximum {MAX_YAML_DEPTH}"),
            ));
        }
        self.bump_nodes(Some(line_no))?;
        let trimmed = raw.trim();
        if trimmed.is_empty() || matches!(trimmed, "null" | "Null" | "NULL" | "~") {
            return Ok(Value::Null);
        }
        if matches!(trimmed, "true" | "True" | "TRUE") {
            return Ok(Value::Bool(true));
        }
        if matches!(trimmed, "false" | "False" | "FALSE") {
            return Ok(Value::Bool(false));
        }
        if trimmed.starts_with('"') {
            return parse_double_quoted(trimmed, self.source_name, line_no).map(Value::String);
        }
        if trimmed.starts_with('\'') {
            return parse_single_quoted(trimmed, self.source_name, line_no).map(Value::String);
        }
        if trimmed.starts_with('[') {
            return self.parse_flow_sequence(trimmed, line_no, depth);
        }
        if trimmed.starts_with('{') {
            return self.parse_flow_mapping(trimmed, line_no, depth);
        }
        if let Ok(int_val) = trimmed.parse::<i64>() {
            return Ok(Value::Number(Number::from(int_val)));
        }
        if let Ok(uint_val) = trimmed.parse::<u64>() {
            return Ok(Value::Number(Number::from(uint_val)));
        }
        if let Ok(float_val) = trimmed.parse::<f64>() {
            if float_val.is_finite() {
                if let Some(num) = Number::from_f64(float_val) {
                    return Ok(Value::Number(num));
                }
            }
        }
        Ok(Value::String(trimmed.to_owned()))
    }

    fn parse_flow_sequence(
        &mut self,
        trimmed: &str,
        line_no: usize,
        depth: usize,
    ) -> Result<Value, AdvancedMiddlewareError> {
        let Some(inner) = trimmed
            .strip_prefix('[')
            .and_then(|val| val.strip_suffix(']'))
        else {
            return Err(self.err(Some(line_no), "unterminated flow sequence"));
        };
        let inner = inner.trim();
        if inner.is_empty() {
            return Ok(Value::Array(Vec::new()));
        }
        let max_items = MAX_YAML_NODES.saturating_sub(self.node_count);
        let parts = split_flow_items(inner, self.source_name, line_no, max_items)?;
        let mut out = Vec::with_capacity(parts.len());
        for part in parts {
            out.push(self.parse_scalar_or_flow(part, line_no, depth.saturating_add(1))?);
        }
        Ok(Value::Array(out))
    }

    fn parse_flow_mapping(
        &mut self,
        trimmed: &str,
        line_no: usize,
        depth: usize,
    ) -> Result<Value, AdvancedMiddlewareError> {
        let Some(inner) = trimmed
            .strip_prefix('{')
            .and_then(|val| val.strip_suffix('}'))
        else {
            return Err(self.err(Some(line_no), "unterminated flow mapping"));
        };
        let inner = inner.trim();
        if inner.is_empty() {
            return Ok(Value::Object(Map::new()));
        }
        let max_items = MAX_YAML_NODES.saturating_sub(self.node_count);
        let parts = split_flow_items(inner, self.source_name, line_no, max_items)?;
        let mut map = Map::new();
        for part in parts {
            let Some((raw_key, raw_val)) = split_mapping_entry(part.trim()) else {
                return Err(self.err(Some(line_no), "invalid entry inside flow mapping"));
            };
            let key = unquote_key(raw_key, self.source_name, line_no)?;
            if map.contains_key(&key) {
                return Err(self.err(
                    Some(line_no),
                    format!(
                        "duplicate key `{}` inside flow mapping",
                        redact_sensitive_text(&key)
                    ),
                ));
            }
            let val = self.parse_scalar_or_flow(raw_val, line_no, depth.saturating_add(1))?;
            map.insert(key, val);
        }
        Ok(Value::Object(map))
    }

    fn parse_block_scalar(
        &mut self,
        header: &str,
        parent_indent: usize,
        header_line: usize,
    ) -> Result<String, AdvancedMiddlewareError> {
        let mut chars = header.chars();
        let style = chars.next().unwrap_or('|');
        let folded = style == '>';
        let mut chomp = BlockChomp::Clip;
        let mut explicit_indent: Option<usize> = None;

        for ch in chars {
            match ch {
                '-' => chomp = BlockChomp::Strip,
                '+' => chomp = BlockChomp::Keep,
                '1'..='9' => {
                    let digit = ch.to_digit(10).unwrap_or(1) as usize;
                    explicit_indent = Some(parent_indent.saturating_add(digit));
                }
                _ => {
                    return Err(self.err(Some(header_line), "invalid block scalar indicator"));
                }
            }
        }

        let mut content_indent = explicit_indent;
        let mut collected: Vec<String> = Vec::new();

        while let Some(line) = self.lines.get(self.pos) {
            let raw = &line.raw_content;
            let all_spaces = raw.bytes().all(|byte| byte == b' ');
            if all_spaces {
                if let Some(base_indent) = content_indent {
                    if raw.len() > base_indent {
                        collected.push(raw.get(base_indent..).unwrap_or("").to_owned());
                    } else {
                        collected.push(String::new());
                    }
                } else {
                    collected.push(String::new());
                }
                self.pos = self.pos.saturating_add(1);
                continue;
            }

            let leading = raw.bytes().take_while(|byte| *byte == b' ').count();
            let min_indent = content_indent.unwrap_or_else(|| parent_indent.saturating_add(1));
            if leading < min_indent {
                break;
            }
            let base_indent = *content_indent.get_or_insert(leading);
            collected.push(raw.get(base_indent..).unwrap_or("").to_owned());
            self.pos = self.pos.saturating_add(1);
        }

        let mut trailing_blanks = 0usize;
        while collected.last().is_some_and(String::is_empty) {
            collected.pop();
            trailing_blanks = trailing_blanks.saturating_add(1);
        }

        let mut joined = if folded {
            fold_block_lines(&collected)
        } else {
            collected.join("\n")
        };

        match chomp {
            BlockChomp::Strip => {}
            BlockChomp::Clip => {
                if !joined.is_empty() {
                    joined.push('\n');
                }
            }
            BlockChomp::Keep => {
                if !joined.is_empty() || trailing_blanks > 0 {
                    joined.push('\n');
                    for _ in 0..trailing_blanks {
                        joined.push('\n');
                    }
                }
            }
        }
        Ok(joined)
    }
}

#[derive(Clone, Copy)]
enum BlockChomp {
    Clip,
    Strip,
    Keep,
}

fn fold_block_lines(lines: &[String]) -> String {
    let mut out = String::new();
    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            let prev_empty = lines
                .get(idx.saturating_sub(1))
                .is_some_and(String::is_empty);
            if line.is_empty() || prev_empty || line.starts_with(' ') {
                out.push('\n');
            } else {
                out.push(' ');
            }
        }
        out.push_str(line);
    }
    out
}

/// Parse a bounded YAML document into a [`serde_json::Value`], rejecting duplicate keys.
pub(crate) fn parse_yaml_document(
    yaml: &str,
    source_name: &str,
) -> Result<Value, AdvancedMiddlewareError> {
    let mut state = ParseState::new(source_name, yaml)?;
    state.skip_ignorable();
    let Some(first) = state.peek() else {
        return Ok(Value::Object(Map::new()));
    };
    let root_indent = first.indent;
    let value = state.parse_block(root_indent, 0)?;
    state.skip_ignorable();
    if let Some(trailing) = state.peek() {
        return Err(state.err(Some(trailing.line_no), "unexpected trailing YAML content"));
    }
    Ok(value)
}

/// Format a YAML scalar string safely for round-tripping through [`parse_yaml_document`].
pub(crate) fn format_yaml_scalar(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_owned())
}

/// Append a potentially multiline string field to YAML output lines using literal block scalars
/// when appropriate.
#[cfg(feature = "advisor")]
pub(crate) fn append_yaml_string_field(
    lines: &mut Vec<String>,
    indent: &str,
    key: &str,
    value: &str,
) {
    let has_leading_ws = value
        .split('\n')
        .any(|line| line.starts_with(' ') || line.starts_with('\t'));
    let has_unsafe_block_char = value.bytes().any(|byte| {
        byte == b'\r' || (byte < 0x20 && byte != b'\n' && byte != b'\t') || byte == 0x7F
    }) || value.contains(['\u{0085}', '\u{2028}', '\u{2029}']);
    if !value.contains('\n') || has_leading_ws || has_unsafe_block_char {
        lines.push(format!("{indent}{key}: {}", format_yaml_scalar(value)));
        return;
    }

    let trailing_newlines = value
        .bytes()
        .rev()
        .take_while(|byte| *byte == b'\n')
        .count();
    let chomp = match trailing_newlines {
        0 => "|2-",
        1 => "|2",
        _ => "|2+",
    };
    let body_len = value.len().saturating_sub(trailing_newlines);
    let body = value.get(..body_len).unwrap_or("");
    lines.push(format!("{indent}{key}: {chomp}"));
    for line in body.split('\n') {
        lines.push(format!("{indent}  {line}"));
    }
    for _ in 1..trailing_newlines {
        lines.push(format!("{indent}  "));
    }
}

fn is_sequence_item(trimmed: &str) -> bool {
    trimmed == "-" || trimmed.starts_with("- ")
}

fn is_block_scalar_header(trimmed: &str) -> bool {
    let Some(first) = trimmed.chars().next() else {
        return false;
    };
    if first != '|' && first != '>' {
        return false;
    }
    trimmed
        .chars()
        .skip(1)
        .all(|ch| matches!(ch, '-' | '+' | '1'..='9'))
}

fn strip_unquoted_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut prev: Option<char> = None;

    for (idx, ch) in line.char_indices() {
        if let Some(active) = quote {
            if active == '"' && escaped {
                escaped = false;
            } else if active == '"' && ch == '\\' {
                escaped = true;
            } else if ch == active {
                quote = None;
            }
        } else {
            if ch == '#' && prev.is_none_or(char::is_whitespace) {
                return line.get(..idx).unwrap_or("");
            }
            if (ch == '"' || ch == '\'')
                && prev.is_none_or(|before| {
                    before.is_whitespace() || matches!(before, ':' | '[' | '{' | ',' | '-')
                })
            {
                quote = Some(ch);
            }
        }
        prev = Some(ch);
    }
    line
}

fn split_mapping_entry(trimmed: &str) -> Option<(&str, &str)> {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut bracket_depth = 0usize;
    let mut brace_depth = 0usize;
    let mut iter = trimmed.char_indices().peekable();

    while let Some((idx, ch)) = iter.next() {
        if let Some(active) = quote {
            if active == '"' && escaped {
                escaped = false;
            } else if active == '"' && ch == '\\' {
                escaped = true;
            } else if ch == active {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' if idx == 0 => quote = Some(ch),
            '[' => bracket_depth = bracket_depth.saturating_add(1),
            ']' => bracket_depth = bracket_depth.saturating_sub(1),
            '{' => brace_depth = brace_depth.saturating_add(1),
            '}' => brace_depth = brace_depth.saturating_sub(1),
            ':' if bracket_depth == 0 && brace_depth == 0 => {
                let next_is_boundary = iter
                    .peek()
                    .is_none_or(|&(_, next_ch)| next_ch == ' ' || next_ch == '\t');
                if next_is_boundary {
                    let key = trimmed.get(..idx)?.trim();
                    let val = trimmed.get(idx.saturating_add(1)..).unwrap_or("");
                    if !key.is_empty() {
                        return Some((key, val));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn unquote_key(
    raw_key: &str,
    source_name: &str,
    line_no: usize,
) -> Result<String, AdvancedMiddlewareError> {
    if raw_key.starts_with('"') {
        return parse_double_quoted(raw_key, source_name, line_no);
    }
    if raw_key.starts_with('\'') {
        return parse_single_quoted(raw_key, source_name, line_no);
    }
    Ok(raw_key.to_owned())
}

fn parse_double_quoted(
    trimmed: &str,
    source_name: &str,
    line_no: usize,
) -> Result<String, AdvancedMiddlewareError> {
    serde_json::from_str::<String>(trimmed).map_err(|_| AdvancedMiddlewareError::YamlParseError {
        source_name: source_name.to_owned(),
        line: Some(line_no),
        reason: "malformed double-quoted YAML string".to_owned(),
    })
}

fn parse_single_quoted(
    trimmed: &str,
    source_name: &str,
    line_no: usize,
) -> Result<String, AdvancedMiddlewareError> {
    let Some(inner) = trimmed
        .strip_prefix('\'')
        .and_then(|val| val.strip_suffix('\''))
    else {
        return Err(AdvancedMiddlewareError::YamlParseError {
            source_name: source_name.to_owned(),
            line: Some(line_no),
            reason: "unterminated single-quoted YAML string".to_owned(),
        });
    };
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\'' {
            if chars.peek() == Some(&'\'') {
                let _ = chars.next();
                out.push('\'');
            } else {
                return Err(AdvancedMiddlewareError::YamlParseError {
                    source_name: source_name.to_owned(),
                    line: Some(line_no),
                    reason: "unescaped single quote inside single-quoted string".to_owned(),
                });
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

fn split_flow_items<'src>(
    inner: &'src str,
    source_name: &str,
    line_no: usize,
    max_items: usize,
) -> Result<Vec<&'src str>, AdvancedMiddlewareError> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut bracket_depth = 0usize;
    let mut brace_depth = 0usize;

    for (idx, ch) in inner.char_indices() {
        if let Some(active) = quote {
            if active == '"' && escaped {
                escaped = false;
            } else if active == '"' && ch == '\\' {
                escaped = true;
            } else if ch == active {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '[' => bracket_depth = bracket_depth.saturating_add(1),
            ']' => {
                bracket_depth = bracket_depth.checked_sub(1).ok_or_else(|| {
                    AdvancedMiddlewareError::YamlParseError {
                        source_name: source_name.to_owned(),
                        line: Some(line_no),
                        reason: "unmatched `]` in flow collection".to_owned(),
                    }
                })?;
            }
            '{' => brace_depth = brace_depth.saturating_add(1),
            '}' => {
                brace_depth = brace_depth.checked_sub(1).ok_or_else(|| {
                    AdvancedMiddlewareError::YamlParseError {
                        source_name: source_name.to_owned(),
                        line: Some(line_no),
                        reason: "unmatched `}` in flow collection".to_owned(),
                    }
                })?;
            }
            ',' if bracket_depth == 0 && brace_depth == 0 => {
                if let Some(piece) = inner.get(start..idx) {
                    if parts.len() >= max_items {
                        return Err(AdvancedMiddlewareError::YamlParseError {
                            source_name: source_name.to_owned(),
                            line: Some(line_no),
                            reason: format!("document exceeds maximum node count {MAX_YAML_NODES}"),
                        });
                    }
                    parts.push(piece.trim());
                }
                start = idx.saturating_add(1);
            }
            _ => {}
        }
    }

    if quote.is_some() || bracket_depth != 0 || brace_depth != 0 {
        return Err(AdvancedMiddlewareError::YamlParseError {
            source_name: source_name.to_owned(),
            line: Some(line_no),
            reason: "unclosed quote or bracket in flow collection".to_owned(),
        });
    }
    if let Some(tail) = inner.get(start..) {
        let trimmed = tail.trim();
        if !trimmed.is_empty() {
            if parts.len() >= max_items {
                return Err(AdvancedMiddlewareError::YamlParseError {
                    source_name: source_name.to_owned(),
                    line: Some(line_no),
                    reason: format!("document exceeds maximum node count {MAX_YAML_NODES}"),
                });
            }
            parts.push(trimmed);
        }
    }
    Ok(parts)
}
