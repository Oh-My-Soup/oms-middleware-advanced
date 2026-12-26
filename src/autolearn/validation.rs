//! Managed skill naming, frontmatter serialization/parsing, description neutralization, and
//! `R13` executable-payload rejection for `autolearn`.

use std::{fmt, str::FromStr};

use oms_sdk::is_bidi_control;
use serde::{Deserialize, Deserializer, Serialize, de};
use serde_json::Value;

use crate::{
    error::AdvancedMiddlewareError,
    redaction::redact_sensitive_text,
    yaml_subset::{format_yaml_scalar, parse_yaml_document},
};

/// Canonical skill file name inside `<managed-skills>/<skill-name>/`.
pub const MANAGED_SKILL_FILENAME: &str = "SKILL.md";

/// Frontmatter key storing structured managed-skill provenance.
pub const MANAGED_SKILL_PROVENANCE_KEY: &str = "x-oms-provenance";

/// Hard UTF-8 byte ceiling for a rendered managed `SKILL.md` file (`CS-37`).
pub const MAX_MANAGED_SKILL_BYTES: usize = 64_000;

/// Maximum byte length of a validated [`ManagedSkillName`].
pub const MAX_MANAGED_SKILL_NAME_LEN: usize = 64;

/// Maximum sanitized byte length of a managed skill's one-line description.
pub const MAX_MANAGED_SKILL_DESCRIPTION_BYTES: usize = 512;

/// Maximum raw input UTF-8 bytes scanned by [`sanitize_managed_description`] (`CS-37`).
const MAX_MANAGED_SKILL_DESCRIPTION_SCAN_BYTES: usize = MAX_MANAGED_SKILL_DESCRIPTION_BYTES * 8;

/// Maximum session/project provenance entries retained per managed skill (`CS-37`).
pub const MAX_PROVENANCE_ENTRIES: usize = 20;

/// Windows reserved device base names rejected for cross-platform safety.
const WINDOWS_RESERVED_NAMES: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

/// Binary executable / archive magic prefixes rejected fail-closed (`R13`).
const BINARY_MAGIC_PREFIXES: &[(&str, &[u8])] = &[
    ("ELF binary", b"\x7fELF"),
    ("PE/MZ executable", b"MZ"),
    ("Mach-O/Java class binary", &[0xCA, 0xFE, 0xBA, 0xBE]),
    ("Mach-O 32-bit binary", &[0xFE, 0xED, 0xFA, 0xCE]),
    ("Mach-O 64-bit binary", &[0xFE, 0xED, 0xFA, 0xCF]),
    ("WebAssembly binary", b"\x00asm"),
    ("ZIP/JAR archive", b"PK\x03\x04"),
];

/// Lowercase HTML/XML/prompt-boundary tag names rejected in opening or closing forms
/// (including whitespace and attribute variants) under `R13`.
const FORBIDDEN_TAG_PATTERNS: &[(&str, &str)] = &[
    (
        "script",
        "HTML/JS `<script>` tag is forbidden in managed skills",
    ),
    (
        "skills",
        "prompt-boundary escape tag `<skills>` / `</skills>` is forbidden",
    ),
    (
        "system",
        "prompt-boundary escape tag `<system>` / `</system>` is forbidden",
    ),
    (
        "system-directive",
        "prompt-boundary escape tag `<system-directive>` / `</system-directive>` is forbidden",
    ),
    (
        "system_directive",
        "prompt-boundary escape tag `<system_directive>` is forbidden",
    ),
    (
        "system_prompt",
        "prompt-boundary escape tag `<system_prompt>` is forbidden",
    ),
];

/// Lowercase active-script / shell-cradle substrings rejected under `R13`.
const FORBIDDEN_PAYLOAD_PATTERNS: &[(&str, &str)] = &[
    (
        "javascript:",
        "active `javascript:` URI is forbidden in managed skills",
    ),
    (
        "vbscript:",
        "active `vbscript:` URI is forbidden in managed skills",
    ),
    (
        "powershell -enc",
        "encoded PowerShell execution payload is forbidden",
    ),
    (
        "powershell -encodedcommand",
        "encoded PowerShell execution payload is forbidden",
    ),
    (
        "chmod +x",
        "marking scripts executable (`chmod +x`) is forbidden in managed skills",
    ),
    (
        "chmod 777",
        "world-executable permission change (`chmod 777`) is forbidden",
    ),
    (
        "chmod 755",
        "executable permission change (`chmod 755`) is forbidden",
    ),
    (
        "eval $(",
        "dynamic command substitution `eval $(...)` is forbidden",
    ),
    (
        "exec /bin/",
        "direct shell exec payload (`exec /bin/...`) is forbidden",
    ),
];

/// Pipe-to-shell execution patterns rejected line-by-line under `R13`.
const PIPE_FETCHERS: &[&str] = &["curl ", "wget ", "base64 -d", "base64 --decode"];
const PIPE_SHELLS: &[&str] = &[
    "| sh", "|sh", "| bash", "|bash", "| zsh", "|zsh", "| python", "| node",
];

/// Validated strict kebab-case managed skill identifier (`^[a-z0-9][a-z0-9-]{0,63}$`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct ManagedSkillName(String);

impl ManagedSkillName {
    /// Normalize (trim + lowercase) and strictly validate a caller-supplied skill name.
    pub fn parse_normalized(raw: &str) -> Result<Self, AdvancedMiddlewareError> {
        let normalized = raw.trim().to_ascii_lowercase();
        Self::parse_strict(&normalized)
    }

    /// Strictly validate an already-lowercase on-disk or canonical skill name without folding case.
    pub fn parse_strict(raw: &str) -> Result<Self, AdvancedMiddlewareError> {
        if raw.is_empty() {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "managed_skill_name",
                reason: "skill name must not be empty".to_owned(),
            });
        }
        if raw.len() > MAX_MANAGED_SKILL_NAME_LEN {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "managed_skill_name",
                reason: format!(
                    "skill name length {} exceeds max {MAX_MANAGED_SKILL_NAME_LEN}",
                    raw.len()
                ),
            });
        }
        if raw.contains("..") || raw.contains('/') || raw.contains('\\') || raw.contains('\0') {
            return Err(AdvancedMiddlewareError::PathConfinedViolation {
                target: redact_sensitive_text(raw),
                reason:
                    "skill name must be a single safe path segment without traversal or slashes"
                        .to_owned(),
            });
        }
        let Some(first) = raw.bytes().next() else {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "managed_skill_name",
                reason: "skill name must not be empty".to_owned(),
            });
        };
        if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "managed_skill_name",
                reason: "skill name must start with a lowercase ASCII letter or digit".to_owned(),
            });
        }
        if !raw
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "managed_skill_name",
                reason: "skill name must contain only lowercase ASCII letters, digits, and `-`"
                    .to_owned(),
            });
        }
        if WINDOWS_RESERVED_NAMES.contains(&raw) {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "managed_skill_name",
                reason: format!("`{raw}` is a reserved cross-platform filename"),
            });
        }
        Ok(Self(raw.to_owned()))
    }

    /// Borrow the validated skill name string.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Relative path `<name>/SKILL.md` strictly inside `managed-skills/`.
    pub fn skill_file_rel_path(&self) -> String {
        format!("{}/{MANAGED_SKILL_FILENAME}", self.0)
    }
}

impl fmt::Display for ManagedSkillName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl FromStr for ManagedSkillName {
    type Err = AdvancedMiddlewareError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::parse_normalized(raw)
    }
}

impl<'de> Deserialize<'de> for ManagedSkillName {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse_normalized(&raw).map_err(de::Error::custom)
    }
}

/// Which tool authored or updated a managed skill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManagedSkillGenerator {
    ManageSkill,
    Learn,
}

impl ManagedSkillGenerator {
    /// Canonical YAML provenance string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ManageSkill => "manage_skill",
            Self::Learn => "learn",
        }
    }

    fn from_yaml_str(raw: &str) -> Option<Self> {
        match raw {
            "manage_skill" => Some(Self::ManageSkill),
            "learn" => Some(Self::Learn),
            _ => None,
        }
    }
}

/// Caller provenance supplied when creating or updating a managed skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedSkillOrigin {
    pub generator: ManagedSkillGenerator,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
}

/// Stored provenance metadata persisted in `SKILL.md` YAML frontmatter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedSkillProvenance {
    pub generator: ManagedSkillGenerator,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at_unix_ms: Option<u64>,
    pub updated_at_unix_ms: u64,
    #[serde(default)]
    pub sessions: Vec<String>,
    #[serde(default)]
    pub projects: Vec<String>,
}

impl ManagedSkillProvenance {
    /// Fold a new write event into optional prior provenance, preserving creation time and
    /// keeping the most recent [`MAX_PROVENANCE_ENTRIES`] sessions and projects.
    pub(crate) fn advance(
        is_create: bool,
        prior: Option<&Self>,
        origin: &ManagedSkillOrigin,
        now_unix_ms: u64,
    ) -> Self {
        let created_at_unix_ms = if is_create {
            Some(now_unix_ms)
        } else {
            prior.and_then(|existing| existing.created_at_unix_ms)
        };
        let sessions = append_bounded_unique(
            prior.map_or(&[][..], |existing| existing.sessions.as_slice()),
            origin.session_id.as_deref(),
        );
        let projects = append_bounded_unique(
            prior.map_or(&[][..], |existing| existing.projects.as_slice()),
            origin.project.as_deref(),
        );
        Self {
            generator: origin.generator,
            created_at_unix_ms,
            updated_at_unix_ms: now_unix_ms,
            sessions,
            projects,
        }
    }
}

/// Parsed representation of an on-disk managed `SKILL.md`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSkillMarkdown {
    pub name: ManagedSkillName,
    pub description: String,
    pub body: String,
    pub provenance: Option<ManagedSkillProvenance>,
}

/// Neutralize a managed skill description so it cannot inject prompt tags or control characters
/// into the system `<skills>` listing (`managed-skills.ts` parity).
pub fn sanitize_managed_description(raw: &str) -> String {
    let bounded_raw = truncate_utf8(raw, MAX_MANAGED_SKILL_DESCRIPTION_SCAN_BYTES);
    let mut cleaned =
        String::with_capacity(bounded_raw.len().min(MAX_MANAGED_SKILL_DESCRIPTION_BYTES));
    let mut pending_space = false;
    let mut prev_tilde = false;

    for ch in bounded_raw.chars() {
        if ch.is_control() || is_bidi_control(ch) || ch.is_whitespace() {
            if !cleaned.is_empty() {
                pending_space = true;
            }
            prev_tilde = false;
            continue;
        }
        if matches!(ch, '<' | '>' | '`') {
            continue;
        }
        if ch == '~' {
            if prev_tilde {
                continue;
            }
            prev_tilde = true;
        } else {
            prev_tilde = false;
        }

        let sep_len = usize::from(pending_space);
        let next_len = cleaned
            .len()
            .saturating_add(sep_len)
            .saturating_add(ch.len_utf8());
        if next_len > MAX_MANAGED_SKILL_DESCRIPTION_BYTES {
            break;
        }
        if pending_space {
            cleaned.push(' ');
            pending_space = false;
        }
        cleaned.push(ch);
    }

    cleaned
}

/// Validate a managed skill Markdown body against `R13` executable, binary, shebang, and
/// prompt-injection payload rules fail-closed.
pub fn validate_skill_body_safe(
    skill_name: &ManagedSkillName,
    body: &str,
    max_bytes: usize,
) -> Result<(), AdvancedMiddlewareError> {
    if body.len() > max_bytes {
        return Err(AdvancedMiddlewareError::LimitExceeded {
            resource: "managed_skill_body_bytes",
            max: max_bytes,
            actual: body.len(),
        });
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
            "managed skill `{skill_name}` requires a non-empty Markdown body"
        )));
    }

    if body.as_bytes().contains(&0) {
        return Err(AdvancedMiddlewareError::ExecutablePayloadRejected {
            skill_name: skill_name.as_str().to_owned(),
            reason: "NUL byte detected in skill payload".to_owned(),
        });
    }

    if body.chars().any(is_bidi_control) {
        return Err(AdvancedMiddlewareError::ExecutablePayloadRejected {
            skill_name: skill_name.as_str().to_owned(),
            reason: "Unicode bidirectional control character is forbidden in managed skills"
                .to_owned(),
        });
    }

    let bytes = trimmed.as_bytes();

    for (label, magic) in BINARY_MAGIC_PREFIXES {
        if bytes.starts_with(magic) {
            return Err(AdvancedMiddlewareError::ExecutablePayloadRejected {
                skill_name: skill_name.as_str().to_owned(),
                reason: format!("{label} header is forbidden in managed skills"),
            });
        }
    }

    let first_line = trimmed.lines().next().unwrap_or("").trim();
    if first_line == "---" {
        return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
            "managed skill `{skill_name}` body must not include raw YAML frontmatter (`---`)"
        )));
    }

    for line in trimmed.lines() {
        let stripped_start = line.trim_start();
        if stripped_start.starts_with("#!") {
            return Err(AdvancedMiddlewareError::ExecutablePayloadRejected {
                skill_name: skill_name.as_str().to_owned(),
                reason: "executable shebang (`#!`) payload is forbidden in managed skills"
                    .to_owned(),
            });
        }
        let lower_line = stripped_start.to_ascii_lowercase();
        let has_fetcher = PIPE_FETCHERS
            .iter()
            .any(|fetcher| lower_line.contains(fetcher));
        let has_pipe_shell = PIPE_SHELLS.iter().any(|shell| lower_line.contains(shell));
        if has_fetcher && has_pipe_shell {
            return Err(AdvancedMiddlewareError::ExecutablePayloadRejected {
                skill_name: skill_name.as_str().to_owned(),
                reason: "remote/decoded pipe-to-shell execution cradle is forbidden".to_owned(),
            });
        }
    }

    let lower_body = trimmed.to_ascii_lowercase();
    for (tag_name, reason) in FORBIDDEN_TAG_PATTERNS {
        if contains_forbidden_tag(&lower_body, tag_name) {
            return Err(AdvancedMiddlewareError::ExecutablePayloadRejected {
                skill_name: skill_name.as_str().to_owned(),
                reason: (*reason).to_owned(),
            });
        }
    }
    for (pattern, reason) in FORBIDDEN_PAYLOAD_PATTERNS {
        if lower_body.contains(pattern) {
            return Err(AdvancedMiddlewareError::ExecutablePayloadRejected {
                skill_name: skill_name.as_str().to_owned(),
                reason: (*reason).to_owned(),
            });
        }
    }

    Ok(())
}

/// Detect opening or closing HTML/prompt-boundary tags (including whitespace/attribute variants
/// such as `< system>`, `</skills >`, `</ skills>`, `<system role="override">`, and `</system>`)
/// without flagging Rust generic type arguments like `Arc<SystemClock>` or `Arc< SystemClock>`.
fn contains_forbidden_tag(lower_text: &str, tag_name: &str) -> bool {
    let mut cursor = lower_text;
    while let Some(open_idx) = cursor.find('<') {
        let after_lt = cursor.get(open_idx.saturating_add(1)..).unwrap_or("");
        let trimmed = after_lt.trim_start();
        let candidate = trimmed.strip_prefix('/').map_or(trimmed, str::trim_start);
        if let Some(after_name) = candidate.strip_prefix(tag_name) {
            let is_tag_boundary = after_name
                .chars()
                .next()
                .is_none_or(|ch| !ch.is_ascii_alphanumeric() && ch != '_');
            if is_tag_boundary {
                return true;
            }
        }
        cursor = after_lt;
    }
    false
}

/// Render canonical frontmatter + Markdown body for a managed `SKILL.md` file, validating final
/// UTF-8 byte length against `max_bytes`.
pub fn render_skill_markdown(
    name: &ManagedSkillName,
    description: &str,
    body: &str,
    provenance: &ManagedSkillProvenance,
    max_bytes: usize,
) -> Result<String, AdvancedMiddlewareError> {
    let clean_desc = sanitize_managed_description(description);
    if clean_desc.is_empty() {
        return Err(AdvancedMiddlewareError::InvalidConstraint(format!(
            "managed skill `{name}` requires a non-empty description"
        )));
    }
    validate_skill_body_safe(name, body, max_bytes)?;

    let mut lines = vec![
        "---".to_owned(),
        format!("name: {}", format_yaml_scalar(name.as_str())),
        format!("description: {}", format_yaml_scalar(&clean_desc)),
        format!("{MANAGED_SKILL_PROVENANCE_KEY}:"),
        format!(
            "  generator: {}",
            format_yaml_scalar(provenance.generator.as_str())
        ),
    ];
    if let Some(created) = provenance.created_at_unix_ms {
        lines.push(format!("  created_at_unix_ms: {created}"));
    }
    lines.push(format!(
        "  updated_at_unix_ms: {}",
        provenance.updated_at_unix_ms
    ));

    if provenance.sessions.is_empty() {
        lines.push("  sessions: []".to_owned());
    } else {
        lines.push("  sessions:".to_owned());
        for session in &provenance.sessions {
            lines.push(format!("    - {}", format_yaml_scalar(session)));
        }
    }

    if provenance.projects.is_empty() {
        lines.push("  projects: []".to_owned());
    } else {
        lines.push("  projects:".to_owned());
        for project in &provenance.projects {
            lines.push(format!("    - {}", format_yaml_scalar(project)));
        }
    }

    lines.push("---".to_owned());
    let mut rendered = lines.join("\n");
    rendered.push_str("\n\n");
    rendered.push_str(body.trim());
    rendered.push('\n');

    if rendered.len() > max_bytes {
        return Err(AdvancedMiddlewareError::LimitExceeded {
            resource: "managed_skill_bytes",
            max: max_bytes,
            actual: rendered.len(),
        });
    }

    Ok(rendered)
}

/// Parse an on-disk managed `SKILL.md` file into validated frontmatter and Markdown body.
pub fn parse_skill_markdown(
    content: &str,
    source_label: &str,
    max_bytes: usize,
) -> Result<ParsedSkillMarkdown, AdvancedMiddlewareError> {
    if content.len() > max_bytes {
        return Err(AdvancedMiddlewareError::LimitExceeded {
            resource: "managed_skill_bytes",
            max: max_bytes,
            actual: content.len(),
        });
    }
    let normalized = content.replace("\r\n", "\n");
    let Some(after_open) = normalized.strip_prefix("---\n") else {
        return Err(AdvancedMiddlewareError::YamlParseError {
            source_name: source_label.to_owned(),
            line: Some(1),
            reason: "managed SKILL.md must begin with `---` YAML frontmatter".to_owned(),
        });
    };

    let Some((frontmatter_src, body_raw)) = split_frontmatter_closing(after_open) else {
        return Err(AdvancedMiddlewareError::YamlParseError {
            source_name: source_label.to_owned(),
            line: None,
            reason: "unterminated `---` YAML frontmatter in SKILL.md".to_owned(),
        });
    };

    let parsed = parse_yaml_document(frontmatter_src, source_label)?;
    let Some(map) = parsed.as_object() else {
        return Err(AdvancedMiddlewareError::YamlParseError {
            source_name: source_label.to_owned(),
            line: None,
            reason: "SKILL.md frontmatter must be a YAML mapping".to_owned(),
        });
    };

    let raw_name = map.get("name").and_then(Value::as_str).ok_or_else(|| {
        AdvancedMiddlewareError::YamlParseError {
            source_name: source_label.to_owned(),
            line: None,
            reason: "SKILL.md frontmatter missing string `name`".to_owned(),
        }
    })?;
    let name = ManagedSkillName::parse_strict(raw_name)?;

    let raw_desc = map.get("description").and_then(Value::as_str).unwrap_or("");
    let description = sanitize_managed_description(raw_desc);
    if description.is_empty() {
        return Err(AdvancedMiddlewareError::YamlParseError {
            source_name: source_label.to_owned(),
            line: None,
            reason: "SKILL.md frontmatter missing non-empty `description`".to_owned(),
        });
    }

    let body = body_raw.trim().to_owned();
    validate_skill_body_safe(&name, &body, max_bytes)?;

    let provenance = map
        .get(MANAGED_SKILL_PROVENANCE_KEY)
        .and_then(parse_provenance_value);

    Ok(ParsedSkillMarkdown {
        name,
        description,
        body,
        provenance,
    })
}

fn split_frontmatter_closing(after_open: &str) -> Option<(&str, &str)> {
    let mut offset = 0usize;
    for line in after_open.split('\n') {
        let line_end = offset.saturating_add(line.len());
        if line.trim() == "---" {
            let frontmatter = after_open.get(..offset)?;
            let body_start = line_end.saturating_add(1).min(after_open.len());
            let body = after_open.get(body_start..).unwrap_or("");
            return Some((frontmatter, body));
        }
        offset = line_end.saturating_add(1);
    }
    None
}

fn parse_provenance_value(value: &Value) -> Option<ManagedSkillProvenance> {
    let map = value.as_object()?;
    let generator = map
        .get("generator")
        .and_then(Value::as_str)
        .and_then(ManagedSkillGenerator::from_yaml_str)?;
    let updated_at_unix_ms = map.get("updated_at_unix_ms").and_then(Value::as_u64)?;
    let created_at_unix_ms = map.get("created_at_unix_ms").and_then(Value::as_u64);
    let sessions = parse_clean_string_list(map.get("sessions"));
    let projects = parse_clean_string_list(map.get("projects"));
    Some(ManagedSkillProvenance {
        generator,
        created_at_unix_ms,
        updated_at_unix_ms,
        sessions,
        projects,
    })
}

fn parse_clean_string_list(value: Option<&Value>) -> Vec<String> {
    let Some(items) = value.and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(Value::as_str)
        .map(sanitize_provenance_string)
        .filter(|entry| !entry.is_empty())
        .take(MAX_PROVENANCE_ENTRIES)
        .collect()
}

fn sanitize_provenance_string(raw: &str) -> String {
    raw.chars()
        .filter(|ch| !ch.is_control() && !is_bidi_control(*ch))
        .collect::<String>()
        .trim()
        .to_owned()
}

fn append_bounded_unique(existing: &[String], candidate: Option<&str>) -> Vec<String> {
    let cleaned = candidate
        .map(sanitize_provenance_string)
        .filter(|val| !val.is_empty());
    let mut list: Vec<String> = existing
        .iter()
        .filter(|item| cleaned.as_deref() != Some(item.as_str()))
        .cloned()
        .collect();
    if let Some(value) = cleaned {
        list.push(value);
    }
    if list.len() > MAX_PROVENANCE_ENTRIES {
        let drop_count = list.len().saturating_sub(MAX_PROVENANCE_ENTRIES);
        list.drain(..drop_count);
    }
    list
}

fn truncate_utf8(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    text.get(..end).unwrap_or("")
}
