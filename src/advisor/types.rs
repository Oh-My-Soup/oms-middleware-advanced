//! Core advisor configuration types (`AdvisorSlug`, `AdvisorSpec`, cadence/scope/backlog enums).

use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, de};

use crate::{error::AdvancedMiddlewareError, redaction::redact_sensitive_text};

/// Maximum byte length of an [`AdvisorSlug`].
const MAX_ADVISOR_SLUG_LEN: usize = 64;

/// Default read-only tool subset granted to an advisor when `tools` is omitted.
pub const ADVISOR_DEFAULT_TOOLS: &[&str] = &["read", "grep", "glob"];

/// Validated, filesystem- and ID-safe slug identifying an advisor (`CS-27`, `CS-82`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct AdvisorSlug(String);

impl AdvisorSlug {
    /// Validate and construct an [`AdvisorSlug`].
    ///
    /// Accepts `1..=64` ASCII lowercase alphanumeric characters or `-`, starting with an
    /// alphanumeric character.
    pub fn new(raw: impl Into<String>) -> Result<Self, AdvancedMiddlewareError> {
        let slug = raw.into();
        if slug.is_empty() {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "advisor_slug",
                reason: "must not be empty".to_owned(),
            });
        }
        if slug.len() > MAX_ADVISOR_SLUG_LEN {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "advisor_slug",
                reason: format!("length {} exceeds max {MAX_ADVISOR_SLUG_LEN}", slug.len()),
            });
        }
        let Some(first) = slug.bytes().next() else {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "advisor_slug",
                reason: "must not be empty".to_owned(),
            });
        };
        if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "advisor_slug",
                reason: "must start with a lowercase ASCII letter or digit".to_owned(),
            });
        }
        if !slug
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "advisor_slug",
                reason: "must contain only lowercase ASCII letters, digits, or `-`".to_owned(),
            });
        }
        Ok(Self(slug))
    }

    /// Borrow the underlying slug string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for AdvisorSlug {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl FromStr for AdvisorSlug {
    type Err = AdvancedMiddlewareError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::new(raw)
    }
}

impl<'de> Deserialize<'de> for AdvisorSlug {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(de::Error::custom)
    }
}

/// Normalize an arbitrary advisor display name into a valid [`AdvisorSlug`], falling back to
/// `"advisor"` when no alphanumeric characters remain.
pub fn slugify_advisor_name(name: &str) -> AdvisorSlug {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            if out.len() >= MAX_ADVISOR_SLUG_LEN {
                break;
            }
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !out.is_empty() && !prev_dash && out.len() < MAX_ADVISOR_SLUG_LEN {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_end_matches('-');
    if trimmed.is_empty() {
        AdvisorSlug("advisor".to_owned())
    } else {
        AdvisorSlug(trimmed.to_owned())
    }
}

/// Cadence governing when an advisor reviews primary agent activity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AdvisorReviewMode {
    /// Review every eligible primary turn (subject to `review_interval`).
    #[default]
    #[serde(rename = "turn")]
    Turn,
    /// Review only at terminal agent-end yields.
    #[serde(rename = "agent-end")]
    AgentEnd,
}

impl AdvisorReviewMode {
    /// Canonical YAML string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Turn => "turn",
            Self::AgentEnd => "agent-end",
        }
    }
}

impl FromStr for AdvisorReviewMode {
    type Err = AdvancedMiddlewareError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "turn" => Ok(Self::Turn),
            "agent-end" | "agent_end" => Ok(Self::AgentEnd),
            other => Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "unknown advisor reviewMode `{}` (expected `turn` or `agent-end`)",
                redact_sensitive_text(other)
            ))),
        }
    }
}

/// Backpressure synchronization mode between the primary agent and advisor backlog.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AdvisorSyncBacklog {
    #[default]
    #[serde(rename = "off")]
    Off,
    #[serde(rename = "1")]
    Max1,
    #[serde(rename = "3")]
    Max3,
    #[serde(rename = "5")]
    Max5,
    #[serde(rename = "strict")]
    Strict,
}

impl AdvisorSyncBacklog {
    /// Canonical YAML string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Max1 => "1",
            Self::Max3 => "3",
            Self::Max5 => "5",
            Self::Strict => "strict",
        }
    }
}

impl FromStr for AdvisorSyncBacklog {
    type Err = AdvancedMiddlewareError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "off" => Ok(Self::Off),
            "1" => Ok(Self::Max1),
            "3" => Ok(Self::Max3),
            "5" => Ok(Self::Max5),
            "strict" => Ok(Self::Strict),
            other => Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "unknown advisor syncBacklog `{}` (expected `off`, `1`, `3`, `5`, or `strict`)",
                redact_sensitive_text(other)
            ))),
        }
    }
}

/// Which session kinds an advisor attaches to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdvisorSessionScope {
    Main,
    Subagent,
    #[default]
    All,
}

impl AdvisorSessionScope {
    /// Canonical YAML string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Subagent => "subagent",
            Self::All => "all",
        }
    }
}

impl FromStr for AdvisorSessionScope {
    type Err = AdvancedMiddlewareError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "main" => Ok(Self::Main),
            "subagent" => Ok(Self::Subagent),
            "all" => Ok(Self::All),
            other => Err(AdvancedMiddlewareError::InvalidConstraint(format!(
                "unknown advisor scope `{}` (expected `main`, `subagent`, or `all`)",
                redact_sensitive_text(other)
            ))),
        }
    }
}

/// Live health state of a configured advisor.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdvisorRuntimeStatus {
    #[default]
    Running,
    Paused,
    QuotaExhausted,
    Error,
    NoModel,
}

/// One advisor entry declared in `WATCHDOG.yml`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisorSpec {
    /// Human-readable advisor display name.
    pub name: String,
    /// Stable normalized slug used for deduplication and commands.
    pub slug: AdvisorSlug,
    /// Optional model selector (e.g. `"anthropic/claude-sonnet-4-5:high"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Optional explicit tool allowlist (`None` = default read-only subset, `Some([])` = none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<String>>,
    /// Specialized advisor review instructions appended to the shared baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Whether this advisor is active (`true` by default).
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Optional maximum non-blocker notes per update (`1..=32`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_notes_per_update: Option<usize>,
    /// Optional per-advisor invocation budget override (`1..=MAX_ADVISOR_INVOCATIONS_LIMIT`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_invocations: Option<usize>,
    /// Review cadence (`turn` or `agent-end`).
    #[serde(default)]
    pub review_mode: AdvisorReviewMode,
    /// Review every Nth eligible update (`>= 1`).
    #[serde(default = "default_review_interval")]
    pub review_interval: u32,
    /// Backpressure sync mode.
    #[serde(default)]
    pub sync_backlog: AdvisorSyncBacklog,
    /// Session scope (`main`, `subagent`, `all`).
    #[serde(default)]
    pub scope: AdvisorSessionScope,
    /// Whether primary reasoning blocks are forwarded to this advisor (`true` by default).
    #[serde(default = "default_true")]
    pub include_reasoning: bool,
}

impl AdvisorSpec {
    /// Construct a default enabled [`AdvisorSpec`] for `name`.
    pub fn new(name: impl Into<String>) -> Result<Self, AdvancedMiddlewareError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(AdvancedMiddlewareError::InvalidIdentifier {
                field: "advisor.name",
                reason: "advisor name must not be empty".to_owned(),
            });
        }
        let slug = slugify_advisor_name(&name);
        Ok(Self {
            name,
            slug,
            model: None,
            tools: None,
            instructions: None,
            enabled: true,
            max_notes_per_update: None,
            max_invocations: None,
            review_mode: AdvisorReviewMode::Turn,
            review_interval: 1,
            sync_backlog: AdvisorSyncBacklog::Off,
            scope: AdvisorSessionScope::All,
            include_reasoning: true,
        })
    }

    /// Return the effective tool names granted to this advisor.
    pub fn effective_tools(&self) -> Vec<String> {
        match &self.tools {
            None => ADVISOR_DEFAULT_TOOLS
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
            Some(explicit) => explicit.clone(),
        }
    }
}

impl fmt::Debug for AdvisorSpec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AdvisorSpec")
            .field("name", &self.name)
            .field("slug", &self.slug)
            .field("model", &self.model)
            .field("tools", &self.tools)
            .field(
                "instructions_redacted",
                &self.instructions.as_deref().map(redact_sensitive_text),
            )
            .field("enabled", &self.enabled)
            .field("max_notes_per_update", &self.max_notes_per_update)
            .field("max_invocations", &self.max_invocations)
            .field("review_mode", &self.review_mode)
            .field("review_interval", &self.review_interval)
            .field("sync_backlog", &self.sync_backlog)
            .field("scope", &self.scope)
            .field("include_reasoning", &self.include_reasoning)
            .finish()
    }
}

const fn default_true() -> bool {
    true
}

const fn default_review_interval() -> u32 {
    1
}
