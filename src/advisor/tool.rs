//! [`AdviseTool`] (`oms_sdk::Tool`) and advisor note delivery / formatting primitives.

use std::{
    cmp::Ordering,
    collections::VecDeque,
    fmt,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ContentBlock, MountMode, SchedulingClass, SpeculationClass,
    ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::{Deserialize, Serialize};

use crate::{
    advisor::guard::{AdvisorEmissionGuard, AdvisorSuppressionReason, normalize_advisor_note},
    redaction::redact_sensitive_text,
};

/// Canonical Slot 3 tool identifier for [`AdviseTool`].
pub const ADVISE_TOOL_ID: &str = "advise";

/// Maximum delivered advisor notes retained in [`AdviseTool`]'s in-memory history (`CS-37`).
pub const MAX_ADVISOR_DELIVERED_NOTES: usize = 256;

/// Maximum accepted byte length of a single advisor note (`CS-37`).
const MAX_ADVISOR_NOTE_BYTES: usize = 8 * 1024;

const ADVISOR_GUIDANCE_ATTR: &str = "weigh, don't blindly obey";
const ADVISOR_ACK_SENT: &str = "Delivered.";
const ADVISOR_ACK_DEFERRED: &str = "Queued for the end of the turn. Do not re-raise.";
const ADVISOR_ACK_CANCELLED: &str = "Dropped: this review was cancelled.";

/// Severity attached to an [`AdvisorNote`].
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum AdvisorSeverity {
    #[default]
    Nit,
    Concern,
    Blocker,
}

impl AdvisorSeverity {
    /// Numeric ordering rank (`1 = nit`, `2 = concern`, `3 = blocker`).
    pub const fn rank(self) -> u8 {
        match self {
            Self::Nit => 1,
            Self::Concern => 2,
            Self::Blocker => 3,
        }
    }

    /// Canonical wire string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nit => "nit",
            Self::Concern => "concern",
            Self::Blocker => "blocker",
        }
    }

    /// Returns `true` for interrupting severities (`Concern` and `Blocker`).
    pub const fn is_interrupting(self) -> bool {
        matches!(self, Self::Concern | Self::Blocker)
    }

    /// Returns `true` if `self` is at least `minimum`.
    pub const fn meets(self, minimum: Self) -> bool {
        self.rank() >= minimum.rank()
    }
}

/// One admitted advisory note produced by an advisor model.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisorNote {
    /// Actionable advice text (sanitized / redacted when logged).
    pub note: String,
    /// Severity level (`Nit`, `Concern`, or `Blocker`).
    #[serde(default)]
    pub severity: AdvisorSeverity,
    /// Optional advisor slug/name that produced this note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advisor: Option<String>,
    /// Optional primary turn number reviewed when this note was created.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<u64>,
}

impl fmt::Debug for AdvisorNote {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AdvisorNote")
            .field("note", &redact_sensitive_text(&self.note))
            .field("severity", &self.severity)
            .field("advisor", &self.advisor)
            .field("turn", &self.turn)
            .finish()
    }
}

/// Order advisor notes newest-turn first, then highest severity first (`Blocker > Concern > Nit`).
pub fn compare_advisor_notes(left: &AdvisorNote, right: &AdvisorNote) -> Ordering {
    right
        .turn
        .unwrap_or(0)
        .cmp(&left.turn.unwrap_or(0))
        .then_with(|| right.severity.rank().cmp(&left.severity.rank()))
}

/// Render a batch of [`AdvisorNote`]s into XML-escaped `<advisory ...>` blocks.
pub fn format_advisor_batch_content(notes: &[AdvisorNote], current_turn: Option<u64>) -> String {
    let mut rendered = Vec::with_capacity(notes.len());
    for entry in notes {
        let mut attrs = String::new();
        if let Some(who) = &entry.advisor {
            attrs.push_str(" advisor=\"");
            attrs.push_str(&escape_xml_attr(who));
            attrs.push('"');
        }
        attrs.push_str(" severity=\"");
        attrs.push_str(entry.severity.as_str());
        attrs.push('"');
        if let (Some(curr), Some(note_turn)) = (current_turn, entry.turn) {
            if curr > note_turn {
                let delta = curr.saturating_sub(note_turn);
                attrs.push_str(" turns_ago=\"");
                attrs.push_str(&delta.to_string());
                attrs.push('"');
            }
        }
        attrs.push_str(" guidance=\"");
        attrs.push_str(ADVISOR_GUIDANCE_ATTR);
        attrs.push('"');
        rendered.push(format!(
            "<advisory{attrs}>\n{}\n</advisory>",
            escape_xml_text(&redact_sensitive_text(&entry.note))
        ));
    }
    rendered.join("\n")
}

/// Routing channel chosen for an admitted [`AdvisorNote`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdvisorDeliveryChannel {
    /// Non-interrupting queue delivered at the next step boundary.
    Aside,
    /// Interrupting steering injection (or triggered continuation turn).
    Steer,
    /// Recorded as a visible card without waking an idle primary run.
    Preserve,
}

/// Current lifecycle phase of the primary agent evaluated during advisor delivery routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrimaryTurnState {
    Streaming,
    Aborting,
    IdleTerminalAnswer,
    IdlePendingWork,
}

/// Inputs governing [`resolve_advisor_delivery_channel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeliveryRoutingContext {
    pub severity: AdvisorSeverity,
    pub continue_severity: AdvisorSeverity,
    pub primary_state: PrimaryTurnState,
    pub auto_resume_suppressed: bool,
    pub interrupt_immune_turn_active: bool,
    pub preserve_only: bool,
}

/// Half-open turn-count window for the post-interrupt advisor cooldown.
pub const fn is_interrupt_immune_turn_active(
    completed_turns: u64,
    immune_turn_start: Option<u64>,
    immune_turns: u64,
) -> bool {
    let Some(start) = immune_turn_start else {
        return false;
    };
    if immune_turns == 0 {
        return false;
    }
    completed_turns < start.saturating_add(immune_turns)
}

/// Decide how an admitted [`AdvisorNote`] reaches the primary agent (`advise-tool.ts` parity).
pub const fn resolve_advisor_delivery_channel(
    ctx: DeliveryRoutingContext,
) -> AdvisorDeliveryChannel {
    let streaming = matches!(ctx.primary_state, PrimaryTurnState::Streaming);
    let aborting = matches!(ctx.primary_state, PrimaryTurnState::Aborting);
    let terminal_idle = matches!(ctx.primary_state, PrimaryTurnState::IdleTerminalAnswer);

    if ctx.preserve_only && !streaming {
        return AdvisorDeliveryChannel::Preserve;
    }
    if terminal_idle {
        if !ctx.severity.meets(ctx.continue_severity) {
            return AdvisorDeliveryChannel::Preserve;
        }
    } else if !ctx.severity.is_interrupting() {
        return AdvisorDeliveryChannel::Aside;
    }
    if ctx.auto_resume_suppressed && (aborting || !streaming) {
        return AdvisorDeliveryChannel::Preserve;
    }
    if ctx.interrupt_immune_turn_active && !matches!(ctx.severity, AdvisorSeverity::Blocker) {
        return if terminal_idle {
            AdvisorDeliveryChannel::Preserve
        } else {
            AdvisorDeliveryChannel::Aside
        };
    }
    AdvisorDeliveryChannel::Steer
}

/// Structured input arguments accepted by [`AdviseTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdviseInput {
    /// Concrete, actionable advice note.
    pub note: String,
    /// Optional severity (`nit` when omitted).
    #[serde(default)]
    pub severity: AdvisorSeverity,
}

/// Structured `details_json` payload returned by [`AdviseTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdviseDetails {
    pub note: String,
    pub severity: AdvisorSeverity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advisor: Option<String>,
    pub accepted: bool,
    pub deferred: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppression_reason: Option<AdvisorSuppressionReason>,
}

/// Receiver invoked whenever [`AdviseTool`] routes an admitted note.
pub trait AdvisorNoteSink: Send + Sync {
    /// Deliver an already-admitted [`AdvisorNote`].
    fn deliver(&self, note: AdvisorNote);
}

#[derive(Debug, Clone)]
struct DeferredNote {
    key: String,
    note: String,
    severity: AdvisorSeverity,
    turn: Option<u64>,
}

#[derive(Debug)]
struct AdviseToolState {
    guard: AdvisorEmissionGuard,
    in_progress_update: bool,
    covered_turn: Option<u64>,
    deferred_notes: VecDeque<DeferredNote>,
    delivered_notes: VecDeque<AdvisorNote>,
    max_delivered_notes: usize,
}

impl AdviseToolState {
    fn record_delivered_note(&mut self, note: AdvisorNote) {
        if self.max_delivered_notes == 0 {
            return;
        }
        while self.delivered_notes.len() >= self.max_delivered_notes {
            let _ = self.delivered_notes.pop_front();
        }
        self.delivered_notes.push_back(note);
    }

    fn push_deferred_note(&mut self, note: DeferredNote) {
        while self.deferred_notes.len() >= MAX_ADVISOR_DELIVERED_NOTES {
            let _ = self.deferred_notes.pop_front();
        }
        self.deferred_notes.push_back(note);
    }
}

/// Slot 3 [`oms_sdk::Tool`] invoked by an advisor model to emit structured critique notes.
pub struct AdviseTool {
    advisor_name: Option<String>,
    sink: Option<Arc<dyn AdvisorNoteSink>>,
    state: Mutex<AdviseToolState>,
}

impl fmt::Debug for AdviseTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AdviseTool")
            .field("advisor_name", &self.advisor_name)
            .field("has_sink", &self.sink.is_some())
            .finish_non_exhaustive()
    }
}

impl AdviseTool {
    /// Create an [`AdviseTool`] with default emission guard settings. Its calls fail until
    /// [`Self::with_sink`] attaches somebody who receives the notes.
    pub fn new(advisor_name: Option<String>, guard: AdvisorEmissionGuard) -> Self {
        Self {
            advisor_name,
            sink: None,
            state: Mutex::new(AdviseToolState {
                guard,
                in_progress_update: false,
                covered_turn: None,
                deferred_notes: VecDeque::new(),
                delivered_notes: VecDeque::new(),
                max_delivered_notes: MAX_ADVISOR_DELIVERED_NOTES,
            }),
        }
    }

    /// Attach a downstream [`AdvisorNoteSink`] receiving every admitted live or flushed note.
    pub fn with_sink(mut self, sink: Arc<dyn AdvisorNoteSink>) -> Self {
        self.sink = Some(sink);
        self
    }

    /// Configure the bounded in-memory delivered-note history cap (clamped to
    /// `0..=MAX_ADVISOR_DELIVERED_NOTES`; set `0` to disable local buffering when a sink is
    /// attached) (`CS-37`).
    pub fn with_max_delivered_notes(self, max_notes: usize) -> Self {
        let clamped = max_notes.min(MAX_ADVISOR_DELIVERED_NOTES);
        {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.max_delivered_notes = clamped;
            while guard.delivered_notes.len() > clamped {
                let _ = guard.delivered_notes.pop_front();
            }
        }
        self
    }

    /// Begin a new advisor review update, resetting the per-update non-blocker budget and flushing
    /// any previously deferred notes when transitioning from an in-progress update to a completed
    /// update.
    pub fn begin_update(&self, in_progress: bool, covered_turn: Option<u64>) {
        let flushed = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let was_in_progress = guard.in_progress_update;
            guard.in_progress_update = in_progress;
            guard.covered_turn = covered_turn;
            guard.guard.begin_update();
            if was_in_progress && !in_progress {
                drain_deferred_locked(&mut guard, self.advisor_name.as_deref())
            } else {
                Vec::new()
            }
        };
        self.deliver_batch(flushed);
    }

    /// Flush withheld notes at a terminal boundary without resetting the current update budget.
    pub fn flush_deferred_notes(&self) {
        let flushed = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.in_progress_update = false;
            drain_deferred_locked(&mut guard, self.advisor_name.as_deref())
        };
        self.deliver_batch(flushed);
    }

    /// Clear all deduplication memory, deferred notes, and buffered delivered notes.
    pub fn reset_delivered_notes(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.guard.reset();
        guard.in_progress_update = false;
        guard.deferred_notes.clear();
        guard.delivered_notes.clear();
    }

    /// Return a bounded snapshot of recent notes delivered through this tool instance.
    pub fn delivered_notes(&self) -> Vec<AdvisorNote> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.delivered_notes.iter().cloned().collect()
    }

    /// Return the count of currently deferred (pending-flush) notes.
    pub fn pending_deferred_count(&self) -> usize {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.deferred_notes.len()
    }

    fn deliver_batch(&self, notes: Vec<AdvisorNote>) {
        if let Some(sink) = &self.sink {
            for note in notes {
                sink.deliver(note);
            }
        }
    }
}

#[async_trait]
impl Tool for AdviseTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: ADVISE_TOOL_ID.to_owned(),
            description: "Emit one concrete, terse, actionable advice note (`nit`, `concern`, or `blocker`) to the watched primary agent.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "required": ["note"],
                "additionalProperties": false,
                "properties": {
                    "note": {
                        "type": "string",
                        "description": "One concrete piece of advice for the watched agent."
                    },
                    "severity": {
                        "type": "string",
                        "enum": ["nit", "concern", "blocker"],
                        "description": "How strongly to weigh this note (defaults to `nit`)."
                    }
                }
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::SessionAppend {
                session_scope: None,
            }],
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let input: AdviseInput =
            serde_json::from_value(invocation.arguments_json).map_err(|err| {
                SdkError::InvalidArgument(format!(
                    "invalid advise tool arguments: {}",
                    redact_sensitive_text(&err.to_string())
                ))
            })?;
        if input.note.len() > MAX_ADVISOR_NOTE_BYTES {
            return Err(SdkError::InvalidArgument(format!(
                "advisor note byte length {} exceeds max {MAX_ADVISOR_NOTE_BYTES}",
                input.note.len()
            )));
        }

        if self.sink.is_none() {
            return Err(SdkError::NotFound(
                "nobody receives advisor notes in this session, so the note was not delivered"
                    .to_owned(),
            ));
        }

        let sanitized_note = redact_sensitive_text(&input.note);

        if ctx.cancel.is_cancelled() {
            return build_advise_output(
                ADVISOR_ACK_CANCELLED,
                AdviseDetails {
                    note: sanitized_note,
                    severity: input.severity,
                    advisor: self.advisor_name.clone(),
                    accepted: false,
                    deferred: false,
                    suppression_reason: None,
                },
            );
        }

        let rank = input.severity.rank();
        let key = normalize_advisor_note(&sanitized_note);

        let (ack_text, details, to_deliver) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| SdkError::Internal("advise tool lock poisoned".to_owned()))?;

            if guard.in_progress_update && input.severity != AdvisorSeverity::Blocker {
                if let Some(existing) = guard.deferred_notes.iter_mut().find(|item| item.key == key)
                {
                    if rank > existing.severity.rank() {
                        existing.severity = input.severity;
                        existing.note.clone_from(&sanitized_note);
                        guard.guard.escalate_pending(&sanitized_note, rank);
                        (
                            ADVISOR_ACK_DEFERRED,
                            AdviseDetails {
                                note: sanitized_note,
                                severity: input.severity,
                                advisor: self.advisor_name.clone(),
                                accepted: true,
                                deferred: true,
                                suppression_reason: None,
                            },
                            None,
                        )
                    } else {
                        let reason = AdvisorSuppressionReason::Duplicate;
                        (
                            reason.ack_message(),
                            AdviseDetails {
                                note: sanitized_note,
                                severity: input.severity,
                                advisor: self.advisor_name.clone(),
                                accepted: false,
                                deferred: false,
                                suppression_reason: Some(reason),
                            },
                            None,
                        )
                    }
                } else {
                    let decision = guard.guard.admit(&sanitized_note, rank, true);
                    if decision.accepted {
                        if let Some(displaced) = decision.displaced_key {
                            guard.deferred_notes.retain(|item| item.key != displaced);
                        }
                        let covered = guard.covered_turn;
                        guard.push_deferred_note(DeferredNote {
                            key,
                            note: sanitized_note.clone(),
                            severity: input.severity,
                            turn: covered,
                        });
                        (
                            ADVISOR_ACK_DEFERRED,
                            AdviseDetails {
                                note: sanitized_note,
                                severity: input.severity,
                                advisor: self.advisor_name.clone(),
                                accepted: true,
                                deferred: true,
                                suppression_reason: None,
                            },
                            None,
                        )
                    } else {
                        let reason = decision
                            .reason
                            .unwrap_or(AdvisorSuppressionReason::Duplicate);
                        (
                            reason.ack_message(),
                            AdviseDetails {
                                note: sanitized_note,
                                severity: input.severity,
                                advisor: self.advisor_name.clone(),
                                accepted: false,
                                deferred: false,
                                suppression_reason: Some(reason),
                            },
                            None,
                        )
                    }
                }
            } else {
                guard.deferred_notes.retain(|item| item.key != key);
                let decision = guard.guard.admit(&sanitized_note, rank, false);
                if decision.accepted {
                    let delivered = AdvisorNote {
                        note: sanitized_note.clone(),
                        severity: input.severity,
                        advisor: self.advisor_name.clone(),
                        turn: guard.covered_turn,
                    };
                    if guard.max_delivered_notes > 0 {
                        guard.record_delivered_note(delivered.clone());
                    }
                    (
                        ADVISOR_ACK_SENT,
                        AdviseDetails {
                            note: sanitized_note,
                            severity: input.severity,
                            advisor: self.advisor_name.clone(),
                            accepted: true,
                            deferred: false,
                            suppression_reason: None,
                        },
                        Some(delivered),
                    )
                } else {
                    let reason = decision
                        .reason
                        .unwrap_or(AdvisorSuppressionReason::Duplicate);
                    (
                        reason.ack_message(),
                        AdviseDetails {
                            note: sanitized_note,
                            severity: input.severity,
                            advisor: self.advisor_name.clone(),
                            accepted: false,
                            deferred: false,
                            suppression_reason: Some(reason),
                        },
                        None,
                    )
                }
            }
        };

        if let Some(note) = to_deliver {
            self.deliver_batch(vec![note]);
        }

        build_advise_output(ack_text, details)
    }
}

fn drain_deferred_locked(
    state: &mut AdviseToolState,
    advisor_name: Option<&str>,
) -> Vec<AdvisorNote> {
    let pending = std::mem::take(&mut state.deferred_notes);
    let mut flushed = Vec::with_capacity(pending.len());
    for item in pending {
        state.guard.mark_routed(&item.note);
        let note = AdvisorNote {
            note: item.note,
            severity: item.severity,
            advisor: advisor_name.map(ToOwned::to_owned),
            turn: item.turn.or(state.covered_turn),
        };
        if state.max_delivered_notes > 0 {
            state.record_delivered_note(note.clone());
        }
        flushed.push(note);
    }
    flushed
}

fn build_advise_output(text: &str, details: AdviseDetails) -> Result<ToolOutput, SdkError> {
    let details_json = serde_json::to_value(details).map_err(|err| {
        SdkError::Internal(format!(
            "serialize advise details: {}",
            redact_sensitive_text(&err.to_string())
        ))
    })?;
    Ok(ToolOutput {
        content_blocks: vec![ContentBlock::Text {
            text: text.to_owned(),
        }],
        details_json,
        is_error: false,
        artifacts: Vec::new(),
    })
}

fn escape_xml_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
    out
}

fn escape_xml_attr(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}
