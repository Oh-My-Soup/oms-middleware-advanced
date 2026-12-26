//! `WATCHDOG.yml` parser, validator, confined loader (`oms-platform-fs-safe::SafeDir`), and
//! canonical serializer.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    str::FromStr,
};

use oms_platform_fs_safe::{EntryKind, SafeDir};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    advisor::{
        guard::{ADVISOR_DEFAULT_BUDGET_PER_UPDATE, ADVISOR_MAX_BUDGET_PER_UPDATE},
        types::{
            AdvisorReviewMode, AdvisorSessionScope, AdvisorSlug, AdvisorSpec, AdvisorSyncBacklog,
            slugify_advisor_name,
        },
    },
    error::AdvancedMiddlewareError,
    redaction::redact_sensitive_text,
    yaml_subset::{append_yaml_string_field, format_yaml_scalar, parse_yaml_document},
};

/// Maximum `WATCHDOG.yml` size loaded from disk (128 KiB, `CS-37`).
pub const MAX_WATCHDOG_YAML_BYTES: usize = 128 * 1024;

/// Maximum number of advisors admitted in a single `WATCHDOG.yml` roster (`CS-37`).
pub const MAX_ADVISORS_IN_WATCHDOG: usize = 32;

/// Hard upper bound for per-session or per-advisor invocation budgets (`CS-37`).
pub const MAX_ADVISOR_INVOCATIONS_LIMIT: usize = 1_024;

/// Built-in OMS tool names admitted in `WATCHDOG.yml` advisor `tools` lists.
const KNOWN_ADVISOR_TOOL_NAMES: &[&str] = &[
    "read",
    "read_file",
    "grep",
    "glob",
    "list_dir",
    "inspect",
    "stat",
    "recall",
    "write",
    "write_file",
    "edit",
    "edit_file",
    "shell",
    "bash",
    "git_status",
    "git_diff",
    "git_log",
];

/// Parsed and validated `WATCHDOG.yml` configuration roster.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchdogConfig {
    /// Shared baseline review instructions prepended to every advisor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Shared default max non-blocker notes per update (`1..=32`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_notes_per_update: Option<usize>,
    /// Shared default invocation budget cap across a session/run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_invocations: Option<usize>,
    /// Deduplicated advisor roster in order of effective precedence.
    #[serde(default)]
    pub advisors: Vec<AdvisorSpec>,
    /// Non-fatal per-entry validation warnings collected while parsing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl fmt::Debug for WatchdogConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WatchdogConfig")
            .field(
                "instructions_redacted",
                &self.instructions.as_deref().map(redact_sensitive_text),
            )
            .field("max_notes_per_update", &self.max_notes_per_update)
            .field("max_invocations", &self.max_invocations)
            .field("advisors", &self.advisors)
            .field("warnings", &self.warnings)
            .finish()
    }
}

impl WatchdogConfig {
    /// Parse a single `WATCHDOG.yml` / `WATCHDOG.yaml` document strictly, validating each advisor
    /// entry individually so a malformed entry is dropped with a warning while valid entries load.
    pub fn parse_yaml(yaml: &str, source_label: &str) -> Result<Self, AdvancedMiddlewareError> {
        if yaml.len() > MAX_WATCHDOG_YAML_BYTES {
            return Err(AdvancedMiddlewareError::LimitExceeded {
                resource: "watchdog_yaml_bytes",
                max: MAX_WATCHDOG_YAML_BYTES,
                actual: yaml.len(),
            });
        }
        let parsed = parse_yaml_document(yaml, source_label)?;
        let Some(root) = parsed.as_object() else {
            return Err(AdvancedMiddlewareError::YamlParseError {
                source_name: source_label.to_owned(),
                line: None,
                reason: "expected a top-level YAML mapping".to_owned(),
            });
        };

        let mut warnings = Vec::new();
        let instructions = match root.get("instructions") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => {
                let trimmed = text.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            }
            Some(_) => {
                warnings.push(format!(
                    "{source_label}: `instructions` must be a string — ignored"
                ));
                None
            }
        };

        let max_notes_per_update = parse_optional_bounded_usize(
            root,
            &["maxNotesPerUpdate", "max_notes_per_update"],
            1,
            ADVISOR_MAX_BUDGET_PER_UPDATE,
            source_label,
            &mut warnings,
        );

        let max_invocations = parse_optional_bounded_usize(
            root,
            &["maxInvocations", "max_invocations"],
            1,
            MAX_ADVISOR_INVOCATIONS_LIMIT,
            source_label,
            &mut warnings,
        );

        let mut advisors_by_slug: BTreeMap<AdvisorSlug, AdvisorSpec> = BTreeMap::new();
        let mut slug_order: Vec<AdvisorSlug> = Vec::new();

        match root.get("advisors") {
            None | Some(Value::Null) => {}
            Some(Value::Array(items)) => {
                if items.len() > MAX_ADVISORS_IN_WATCHDOG {
                    return Err(AdvancedMiddlewareError::LimitExceeded {
                        resource: "watchdog_advisors",
                        max: MAX_ADVISORS_IN_WATCHDOG,
                        actual: items.len(),
                    });
                }
                for (index, item) in items.iter().enumerate() {
                    if let Some(spec) =
                        parse_advisor_entry(item, index, source_label, &mut warnings)
                    {
                        if !advisors_by_slug.contains_key(&spec.slug) {
                            slug_order.push(spec.slug.clone());
                        }
                        advisors_by_slug.insert(spec.slug.clone(), spec);
                    }
                }
            }
            Some(_) => {
                warnings.push(format!(
                    "{source_label}: `advisors` must be a list — ignored"
                ));
            }
        }

        let advisors = slug_order
            .into_iter()
            .filter_map(|slug| advisors_by_slug.remove(&slug))
            .collect();

        Ok(Self {
            instructions,
            max_notes_per_update,
            max_invocations,
            advisors,
            warnings,
        })
    }

    /// Load a `WATCHDOG.yml` file strictly inside a confined [`SafeDir`], refusing symlinks and
    /// path escapes fail-closed (`CS-85`).
    pub fn load_from_safe_dir(
        dir: &SafeDir,
        rel_path: &str,
    ) -> Result<Self, AdvancedMiddlewareError> {
        let read = dir.read_file_bounded(rel_path, MAX_WATCHDOG_YAML_BYTES)?;
        if read.truncated {
            return Err(AdvancedMiddlewareError::LimitExceeded {
                resource: "watchdog_yaml_bytes",
                max: MAX_WATCHDOG_YAML_BYTES,
                actual: usize::try_from(read.total_size_bytes).unwrap_or(usize::MAX),
            });
        }
        let text =
            String::from_utf8(read.bytes).map_err(|_| AdvancedMiddlewareError::YamlParseError {
                source_name: rel_path.to_owned(),
                line: None,
                reason: "WATCHDOG file is not valid UTF-8".to_owned(),
            })?;
        Self::parse_yaml(&text, rel_path)
    }

    /// Discover and merge `WATCHDOG.yml` / `WATCHDOG.yaml` files across optional `user_dir` and
    /// `project_dir` (checking both `.oms/WATCHDOG.{yml,yaml}` and `WATCHDOG.{yml,yaml}`).
    ///
    /// The files of the user decide which advisors there are. Those of a project can come from
    /// somebody else, so they only lower limits, remove tools and disable advisors. A warning names
    /// everything else in them.
    pub fn discover_in_safe_dir(
        project_dir: &SafeDir,
        user_dir: Option<&SafeDir>,
    ) -> Result<Self, AdvancedMiddlewareError> {
        let mut merged = Self::default();
        let user_files = user_dir
            .into_iter()
            .flat_map(|root| ["WATCHDOG.yaml", "WATCHDOG.yml"].map(|rel_path| (root, rel_path)));
        for (user_root, rel_path) in user_files {
            if let Some(layer) = Self::load_optional(user_root, rel_path)? {
                merged.override_with(layer)?;
            }
        }

        for rel_path in [
            ".oms/WATCHDOG.yaml",
            ".oms/WATCHDOG.yml",
            "WATCHDOG.yaml",
            "WATCHDOG.yml",
        ] {
            if let Some(layer) = Self::load_optional(project_dir, rel_path)? {
                merged.restrict_with(layer, rel_path);
            }
        }
        Ok(merged)
    }

    fn load_optional(
        root: &SafeDir,
        rel_path: &str,
    ) -> Result<Option<Self>, AdvancedMiddlewareError> {
        let stat = match root.stat_entry(rel_path) {
            Ok(info) => info,
            Err(oms_platform_fs_safe::FsSafeError::NotFound { .. }) => return Ok(None),
            Err(err) => return Err(err.into()),
        };
        if stat.kind != EntryKind::File {
            return Err(AdvancedMiddlewareError::PathConfinedViolation {
                target: rel_path.to_owned(),
                reason: format!(
                    "WATCHDOG config must be a regular file (found {:?})",
                    stat.kind
                ),
            });
        }
        Self::load_from_safe_dir(root, rel_path).map(Some)
    }

    /// Apply another file of the same user. It replaces limits and advisors with the same
    /// [`AdvisorSlug`] and adds its instructions.
    fn override_with(&mut self, layer: Self) -> Result<(), AdvancedMiddlewareError> {
        self.warnings.extend(layer.warnings);
        self.instructions = match (self.instructions.take(), layer.instructions) {
            (Some(first), Some(second)) => Some(format!("{first}\n\n{second}")),
            (first, second) => first.or(second),
        };
        self.max_notes_per_update = layer.max_notes_per_update.or(self.max_notes_per_update);
        self.max_invocations = layer.max_invocations.or(self.max_invocations);

        for spec in layer.advisors {
            let same = self.advisors.iter_mut().find(|own| own.slug == spec.slug);
            if let Some(own) = same {
                *own = spec;
                continue;
            }
            if self.advisors.len() >= MAX_ADVISORS_IN_WATCHDOG {
                return Err(AdvancedMiddlewareError::LimitExceeded {
                    resource: "watchdog_advisors",
                    max: MAX_ADVISORS_IN_WATCHDOG,
                    actual: self.advisors.len().saturating_add(1),
                });
            }
            self.advisors.push(spec);
        }
        Ok(())
    }

    /// Apply a file of the project, which can only take something away.
    fn restrict_with(&mut self, layer: Self, source_label: &str) {
        self.warnings.extend(layer.warnings);
        if layer.instructions.is_some() {
            self.warnings.push(format!(
                "{source_label}: `instructions` ignored, a project cannot instruct advisors"
            ));
        }

        for spec in layer.advisors {
            let label = redact_sensitive_text(&spec.name);
            let Some(index) = self.advisors.iter().position(|own| own.slug == spec.slug) else {
                self.warnings.push(format!(
                    "{source_label}: advisor \"{label}\" ignored, a project cannot add advisors"
                ));
                continue;
            };
            if spec.model.is_some() || spec.instructions.is_some() {
                self.warnings.push(format!(
                    "{source_label}: advisor \"{label}\" keeps its model and instructions, a project cannot change them"
                ));
            }

            let current_notes = self
                .advisors
                .get(index)
                .map_or(0, |own| self.effective_max_notes_for(own));
            if let Some(own) = self.advisors.get_mut(index) {
                restrict_advisor(own, spec, current_notes);
            }
        }

        if let Some(max_notes) = layer.max_notes_per_update {
            let current = self
                .max_notes_per_update
                .unwrap_or(ADVISOR_DEFAULT_BUDGET_PER_UPDATE);
            self.max_notes_per_update = Some(current.min(max_notes));
        }
        self.max_invocations = lower_limit(self.max_invocations, layer.max_invocations);
    }

    /// Serialize this configuration back into canonical hand-editable `WATCHDOG.yml` text.
    pub fn to_yaml(&self) -> String {
        let mut lines = Vec::new();
        if let Some(instructions) = self.instructions.as_deref().map(str::trim) {
            if !instructions.is_empty() {
                append_yaml_string_field(&mut lines, "", "instructions", instructions);
            }
        }
        if let Some(max_notes) = self.max_notes_per_update {
            lines.push(format!("maxNotesPerUpdate: {max_notes}"));
        }
        if let Some(max_inv) = self.max_invocations {
            lines.push(format!("maxInvocations: {max_inv}"));
        }
        if !self.advisors.is_empty() {
            lines.push("advisors:".to_owned());
            for advisor in &self.advisors {
                lines.push(format!("  - name: {}", format_yaml_scalar(&advisor.name)));
                if let Some(model) = advisor.model.as_deref().map(str::trim) {
                    if !model.is_empty() {
                        lines.push(format!("    model: {}", format_yaml_scalar(model)));
                    }
                }
                if let Some(tools) = &advisor.tools {
                    if tools.is_empty() {
                        lines.push("    tools: []".to_owned());
                    } else {
                        lines.push("    tools:".to_owned());
                        for tool_name in tools {
                            lines.push(format!("      - {}", format_yaml_scalar(tool_name)));
                        }
                    }
                }
                lines.push(format!(
                    "    reviewMode: {}",
                    format_yaml_scalar(advisor.review_mode.as_str())
                ));
                lines.push(format!("    reviewInterval: {}", advisor.review_interval));
                lines.push(format!(
                    "    syncBacklog: {}",
                    format_yaml_scalar(advisor.sync_backlog.as_str())
                ));
                if let Some(instr) = advisor.instructions.as_deref().map(str::trim) {
                    if !instr.is_empty() {
                        append_yaml_string_field(&mut lines, "    ", "instructions", instr);
                    }
                }
                lines.push(format!("    enabled: {}", advisor.enabled));
                if let Some(max_notes) = advisor.max_notes_per_update {
                    lines.push(format!("    maxNotesPerUpdate: {max_notes}"));
                }
                if let Some(max_inv) = advisor.max_invocations {
                    lines.push(format!("    maxInvocations: {max_inv}"));
                }
                lines.push(format!(
                    "    scope: {}",
                    format_yaml_scalar(advisor.scope.as_str())
                ));
                lines.push(format!(
                    "    includeReasoning: {}",
                    advisor.include_reasoning
                ));
            }
        }
        if lines.is_empty() {
            String::new()
        } else {
            let mut rendered = lines.join("\n");
            rendered.push('\n');
            rendered
        }
    }

    /// Return the effective per-update non-blocker note budget for `advisor`.
    pub fn effective_max_notes_for(&self, advisor: &AdvisorSpec) -> usize {
        advisor
            .max_notes_per_update
            .or(self.max_notes_per_update)
            .unwrap_or(ADVISOR_DEFAULT_BUDGET_PER_UPDATE)
            .clamp(1, ADVISOR_MAX_BUDGET_PER_UPDATE)
    }
}

/// Apply the entry of a project to an advisor of the user, which has `current_notes` per update.
fn restrict_advisor(own: &mut AdvisorSpec, project: AdvisorSpec, current_notes: usize) {
    own.enabled &= project.enabled;
    own.max_invocations = lower_limit(own.max_invocations, project.max_invocations);
    if let Some(max_notes) = project.max_notes_per_update {
        own.max_notes_per_update = Some(current_notes.min(max_notes));
    }
    if let Some(allowed) = project.tools {
        let mut tools = own.effective_tools();
        tools.retain(|tool| allowed.contains(tool));
        own.tools = Some(tools);
    }
}

/// The lower one of two limits, where `None` is no limit.
fn lower_limit(first: Option<usize>, second: Option<usize>) -> Option<usize> {
    match (first, second) {
        (Some(first), Some(second)) => Some(first.min(second)),
        (first, second) => first.or(second),
    }
}

fn parse_advisor_entry(
    raw: &Value,
    index: usize,
    source_label: &str,
    warnings: &mut Vec<String>,
) -> Option<AdvisorSpec> {
    let ordinal = index.saturating_add(1);
    let Some(map) = raw.as_object() else {
        warnings.push(format!(
            "{source_label}: advisor #{ordinal} dropped — entry must be a mapping"
        ));
        return None;
    };

    let raw_name = match map.get("name") {
        Some(Value::String(name)) if !name.trim().is_empty() => name.trim().to_owned(),
        _ => {
            warnings.push(format!(
                "{source_label}: advisor #{ordinal} dropped — missing non-empty string `name`"
            ));
            return None;
        }
    };
    let label = format!("\"{}\"", redact_sensitive_text(&raw_name));
    let slug = slugify_advisor_name(&raw_name);

    let model = match map.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Some(_) => {
            warnings.push(format!(
                "{source_label}: advisor {label} dropped — `model` must be a string"
            ));
            return None;
        }
    };

    let tools = match map.get("tools") {
        None | Some(Value::Null) => None,
        Some(Value::Array(items)) => {
            let mut parsed_tools = Vec::with_capacity(items.len());
            for item in items {
                let Some(tool_str) = item.as_str() else {
                    warnings.push(format!(
                        "{source_label}: advisor {label} dropped — `tools` must be a list of strings"
                    ));
                    return None;
                };
                parsed_tools.push(tool_str.to_owned());
            }
            Some(filter_advisor_tools(
                parsed_tools,
                source_label,
                &label,
                warnings,
            ))
        }
        Some(_) => {
            warnings.push(format!(
                "{source_label}: advisor {label} dropped — `tools` must be a list of strings"
            ));
            return None;
        }
    };

    let review_mode = match get_any_key(map, &["reviewMode", "review_mode"]) {
        None | Some(Value::Null) => AdvisorReviewMode::Turn,
        Some(Value::String(raw_mode)) => match AdvisorReviewMode::from_str(raw_mode) {
            Ok(mode) => mode,
            Err(err) => {
                warnings.push(format!("{source_label}: advisor {label} dropped — {err}"));
                return None;
            }
        },
        Some(_) => {
            warnings.push(format!(
                "{source_label}: advisor {label} dropped — `reviewMode` must be a string"
            ));
            return None;
        }
    };

    let review_interval = match get_any_key(map, &["reviewInterval", "review_interval"]) {
        None | Some(Value::Null) => 1u32,
        Some(Value::Number(num)) => match num.as_u64().and_then(|val| u32::try_from(val).ok()) {
            Some(interval) if interval >= 1 => interval,
            _ => {
                warnings.push(format!(
                    "{source_label}: advisor {label} dropped — `reviewInterval` must be an integer >= 1"
                ));
                return None;
            }
        },
        Some(_) => {
            warnings.push(format!(
                "{source_label}: advisor {label} dropped — `reviewInterval` must be an integer >= 1"
            ));
            return None;
        }
    };

    let sync_backlog = match get_any_key(map, &["syncBacklog", "sync_backlog"]) {
        None | Some(Value::Null) => AdvisorSyncBacklog::Off,
        Some(Value::String(text)) => match AdvisorSyncBacklog::from_str(text) {
            Ok(mode) => mode,
            Err(err) => {
                warnings.push(format!("{source_label}: advisor {label} dropped — {err}"));
                return None;
            }
        },
        Some(Value::Number(num)) => match num.as_u64() {
            Some(1) => AdvisorSyncBacklog::Max1,
            Some(3) => AdvisorSyncBacklog::Max3,
            Some(5) => AdvisorSyncBacklog::Max5,
            _ => {
                warnings.push(format!(
                    "{source_label}: advisor {label} dropped — numeric `syncBacklog` must be 1, 3, or 5"
                ));
                return None;
            }
        },
        Some(_) => {
            warnings.push(format!(
                "{source_label}: advisor {label} dropped — invalid `syncBacklog`"
            ));
            return None;
        }
    };

    let scope = match map.get("scope") {
        None | Some(Value::Null) => AdvisorSessionScope::All,
        Some(Value::String(text)) => match AdvisorSessionScope::from_str(text) {
            Ok(val) => val,
            Err(err) => {
                warnings.push(format!("{source_label}: advisor {label} dropped — {err}"));
                return None;
            }
        },
        Some(_) => {
            warnings.push(format!(
                "{source_label}: advisor {label} dropped — `scope` must be a string"
            ));
            return None;
        }
    };

    let enabled = match map.get("enabled") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            warnings.push(format!(
                "{source_label}: advisor {label} dropped — `enabled` must be a boolean"
            ));
            return None;
        }
    };

    let include_reasoning = match get_any_key(map, &["includeReasoning", "include_reasoning"]) {
        None | Some(Value::Null) => true,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            warnings.push(format!(
                "{source_label}: advisor {label} dropped — `includeReasoning` must be a boolean"
            ));
            return None;
        }
    };

    let instructions = match map.get("instructions") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Some(_) => {
            warnings.push(format!(
                "{source_label}: advisor {label} dropped — `instructions` must be a string"
            ));
            return None;
        }
    };

    let max_notes_per_update = parse_optional_bounded_usize(
        map,
        &["maxNotesPerUpdate", "max_notes_per_update"],
        1,
        ADVISOR_MAX_BUDGET_PER_UPDATE,
        source_label,
        warnings,
    );

    let max_invocations = parse_optional_bounded_usize(
        map,
        &["maxInvocations", "max_invocations"],
        1,
        MAX_ADVISOR_INVOCATIONS_LIMIT,
        source_label,
        warnings,
    );

    Some(AdvisorSpec {
        name: raw_name,
        slug,
        model,
        tools,
        instructions,
        enabled,
        max_notes_per_update,
        max_invocations,
        review_mode,
        review_interval,
        sync_backlog,
        scope,
        include_reasoning,
    })
}

fn filter_advisor_tools(
    raw_tools: Vec<String>,
    source_label: &str,
    advisor_label: &str,
    warnings: &mut Vec<String>,
) -> Vec<String> {
    if raw_tools.is_empty() {
        return Vec::new();
    }
    let mut seen = BTreeSet::new();
    let mut kept = Vec::new();
    for raw_name in raw_tools {
        let normalized = match raw_name.trim().to_ascii_lowercase().as_str() {
            "search" => "grep".to_owned(),
            "find" => "glob".to_owned(),
            other => other.to_owned(),
        };
        if KNOWN_ADVISOR_TOOL_NAMES.contains(&normalized.as_str()) {
            if seen.insert(normalized.clone()) {
                kept.push(normalized);
            }
        } else {
            warnings.push(format!(
                "{source_label}: advisor {advisor_label} dropped unknown tool `{}`",
                redact_sensitive_text(&raw_name)
            ));
        }
    }
    if kept.is_empty() {
        warnings.push(format!(
            "{source_label}: advisor {advisor_label} has no recognized tools in explicit allowlist — granting empty toolset"
        ));
    }
    kept
}

fn get_any_key<'map>(map: &'map Map<String, Value>, keys: &[&str]) -> Option<&'map Value> {
    keys.iter().find_map(|key| map.get(*key))
}

fn parse_optional_bounded_usize(
    map: &Map<String, Value>,
    keys: &[&str],
    min_val: usize,
    max_val: usize,
    source_label: &str,
    warnings: &mut Vec<String>,
) -> Option<usize> {
    let primary_key = keys.first().copied().unwrap_or("value");
    match get_any_key(map, keys) {
        None | Some(Value::Null) => None,
        Some(Value::Number(num)) => match num.as_u64().and_then(|val| usize::try_from(val).ok()) {
            Some(val) if val >= min_val && val <= max_val => Some(val),
            _ => {
                warnings.push(format!(
                    "{source_label}: `{primary_key}` must be an integer in {min_val}..={max_val} — ignored"
                ));
                None
            }
        },
        Some(_) => {
            warnings.push(format!(
                "{source_label}: `{primary_key}` must be an integer — ignored"
            ));
            None
        }
    }
}
