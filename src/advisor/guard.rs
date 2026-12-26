//! Per-session policy gate for advisor `advise()` calls (`emission-guard.ts` parity).
//!
//! Enforces, in strict order:
//! 1. Empty / whitespace rejection (`Empty`)
//! 2. Content-free filler / endorsement suppression (`Noise`)
//! 3. Session-scoped FIFO-bounded rank-aware deduplication (`Duplicate`, permitting strict
//!    severity escalations such as `Nit -> Concern -> Blocker`)
//! 4. Per-update non-blocker note budget (`RateLimit`), with `Blocker` exempt and pending-slot
//!    displacement when a strictly higher-ranked non-blocker arrives while the budget is full.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

/// Default FIFO history capacity for normalized deduplication keys (`CS-37`).
pub const ADVISOR_DEFAULT_HISTORY_CAPACITY: usize = 4_096;

/// Maximum non-blocker advice notes permitted per update cycle across all configurations.
pub const ADVISOR_MAX_BUDGET_PER_UPDATE: usize = 32;

/// Default non-blocker advice notes permitted per update cycle when unspecified.
pub const ADVISOR_DEFAULT_BUDGET_PER_UPDATE: usize = 4;

/// Severity rank assigned to `Blocker` (exempt from per-update non-blocker budget).
const BLOCKER_RANK: u8 = 3;

/// Normalized phrases that carry zero actionable content and must be suppressed.
const SUPPRESSED_NORMALIZED_PHRASES: &[&str] = &[
    "stop",
    "stop here",
    "stop now",
    "halt",
    "abort",
    "done",
    "task done",
    "task complete",
    "complete",
    "finished",
    "ok",
    "okay",
    "ok done",
    "no issue",
    "no issues",
    "no issue continue",
    "no issues continue",
    "no concerns",
    "no concern",
    "nothing to add",
    "nothing to flag",
    "nothing to report",
    "no notes",
    "no further input",
    "no further input needed",
    "no further input required",
    "no further watcher input",
    "no further watcher input needed",
    "no further advice",
    "no further advice needed",
    "lgtm",
    "looks good",
    "all good",
    "agent is on track",
    "agent on track",
    "on track",
    "continue",
    "carry on",
];

/// Truthful reason why an advisor note was suppressed by [`AdvisorEmissionGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AdvisorSuppressionReason {
    Empty,
    Noise,
    Duplicate,
    RateLimit,
}

impl AdvisorSuppressionReason {
    /// Human-readable acknowledgment returned to the advisor model.
    pub const fn ack_message(self) -> &'static str {
        match self {
            Self::Empty => "Dropped: empty note.",
            Self::Noise => "Dropped: nothing actionable.",
            Self::Duplicate => "Dropped: already raised.",
            Self::RateLimit => "Dropped: this update's advice budget is spent.",
        }
    }
}

/// Admission decision returned by [`AdvisorEmissionGuard::admit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisorAdmission {
    /// Whether the proposed note may reach the primary agent.
    pub accepted: bool,
    /// Suppression reason when `accepted` is `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<AdvisorSuppressionReason>,
    /// Normalized key of a still-pending note from the same update displaced by this strictly
    /// higher-severity admission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displaced_key: Option<String>,
}

/// Case-insensitive, punctuation-folded normalization collapsing non-alphanumeric runs to single
/// spaces so `"Stop."`, `"*STOP*"`, and `"  stop  "` map to `"stop"`.
pub fn normalize_advisor_note(note: &str) -> String {
    let mut out = String::with_capacity(note.len());
    let mut in_gap = true;
    for ch in note.chars() {
        if ch.is_alphanumeric() {
            for lower_ch in ch.to_lowercase() {
                out.push(lower_ch);
            }
            in_gap = false;
        } else if !in_gap {
            out.push(' ');
            in_gap = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BudgetSlot {
    key: String,
    rank: u8,
    pending: bool,
}

/// Single admission authority guarding primary transcripts against advisor noise, duplicates, and
/// update flooding.
#[derive(Debug, Clone)]
pub struct AdvisorEmissionGuard {
    seen: BTreeMap<String, u8>,
    seen_order: VecDeque<String>,
    slots: Vec<BudgetSlot>,
    capacity: usize,
    budget_per_update: usize,
}

impl Default for AdvisorEmissionGuard {
    fn default() -> Self {
        Self::new(
            ADVISOR_DEFAULT_HISTORY_CAPACITY,
            ADVISOR_DEFAULT_BUDGET_PER_UPDATE,
        )
    }
}

impl AdvisorEmissionGuard {
    /// Construct an [`AdvisorEmissionGuard`] with explicit bounded dedupe capacity and per-update
    /// non-blocker note budget.
    pub fn new(capacity: usize, budget_per_update: usize) -> Self {
        let clamped_capacity = capacity.max(1);
        let clamped_budget = budget_per_update.clamp(1, ADVISOR_MAX_BUDGET_PER_UPDATE);
        Self {
            seen: BTreeMap::new(),
            seen_order: VecDeque::new(),
            slots: Vec::new(),
            capacity: clamped_capacity,
            budget_per_update: clamped_budget,
        }
    }

    /// Configured per-update non-blocker budget.
    pub const fn budget_per_update(&self) -> usize {
        self.budget_per_update
    }

    /// Update the per-update non-blocker budget (clamped to `1..=32`).
    pub fn set_budget_per_update(&mut self, budget: usize) {
        self.budget_per_update = budget.clamp(1, ADVISOR_MAX_BUDGET_PER_UPDATE);
    }

    /// Reset all session deduplication and per-update budget state.
    pub fn reset(&mut self) {
        self.seen.clear();
        self.seen_order.clear();
        self.slots.clear();
    }

    /// Begin a fresh advisor update cycle, clearing only per-update non-blocker slots.
    pub fn begin_update(&mut self) {
        self.slots.clear();
    }

    /// Escalate a still-pending note in place without consuming a second budget slot.
    pub fn escalate_pending(&mut self, note: &str, rank: u8) {
        let key = normalize_advisor_note(note);
        if key.is_empty() {
            return;
        }
        let seen_rank = self.seen.get(&key).copied().unwrap_or(0);
        if rank <= seen_rank {
            return;
        }
        self.record_rank(key.clone(), rank);
        if let Some(slot) = self.slots.iter_mut().find(|entry| entry.key == key) {
            if slot.rank < rank {
                slot.rank = rank;
            }
        }
    }

    /// Mark a previously pending note as routed so its slot can no longer be displaced.
    pub fn mark_routed(&mut self, note: &str) {
        let key = normalize_advisor_note(note);
        if let Some(slot) = self.slots.iter_mut().find(|entry| entry.key == key) {
            slot.pending = false;
        }
    }

    /// Evaluate whether `note` with severity `rank` (`1=nit`, `2=concern`, `3=blocker`) is admitted.
    pub fn admit(&mut self, note: &str, rank: u8, pending: bool) -> AdvisorAdmission {
        let key = normalize_advisor_note(note);
        if key.is_empty() {
            return AdvisorAdmission {
                accepted: false,
                reason: Some(AdvisorSuppressionReason::Empty),
                displaced_key: None,
            };
        }
        if SUPPRESSED_NORMALIZED_PHRASES.contains(&key.as_str()) {
            return AdvisorAdmission {
                accepted: false,
                reason: Some(AdvisorSuppressionReason::Noise),
                displaced_key: None,
            };
        }
        let seen_rank = self.seen.get(&key).copied().unwrap_or(0);
        if rank <= seen_rank {
            return AdvisorAdmission {
                accepted: false,
                reason: Some(AdvisorSuppressionReason::Duplicate),
                displaced_key: None,
            };
        }

        let mut displaced_key = None;
        let own_pos = self.slots.iter().position(|entry| entry.key == key);

        if rank >= BLOCKER_RANK {
            if let Some(pos) = own_pos {
                if self.slots.get(pos).is_some_and(|entry| entry.pending) {
                    self.slots.remove(pos);
                }
            }
        } else if let Some(pos) = own_pos {
            if let Some(slot) = self.slots.get_mut(pos) {
                slot.rank = rank;
            }
        } else if self.slots.len() < self.budget_per_update {
            self.slots.push(BudgetSlot {
                key: key.clone(),
                rank,
                pending,
            });
        } else {
            let mut min_pending_pos: Option<(usize, u8)> = None;
            for (idx, slot) in self.slots.iter().enumerate() {
                if !slot.pending {
                    continue;
                }
                let replace = match min_pending_pos {
                    None => true,
                    Some((_, min_rank)) => slot.rank < min_rank,
                };
                if replace {
                    min_pending_pos = Some((idx, slot.rank));
                }
            }

            if let Some((min_idx, min_rank)) = min_pending_pos {
                if rank > min_rank {
                    if let Some(slot) = self.slots.get_mut(min_idx) {
                        displaced_key = Some(slot.key.clone());
                        *slot = BudgetSlot {
                            key: key.clone(),
                            rank,
                            pending,
                        };
                    }
                } else {
                    return AdvisorAdmission {
                        accepted: false,
                        reason: Some(AdvisorSuppressionReason::RateLimit),
                        displaced_key: None,
                    };
                }
            } else {
                return AdvisorAdmission {
                    accepted: false,
                    reason: Some(AdvisorSuppressionReason::RateLimit),
                    displaced_key: None,
                };
            }
        }

        self.record_rank(key, rank);
        AdvisorAdmission {
            accepted: true,
            reason: None,
            displaced_key,
        }
    }

    fn record_rank(&mut self, key: String, rank: u8) {
        let is_new = !self.seen.contains_key(&key);
        self.seen.insert(key.clone(), rank);
        if !is_new {
            return;
        }
        self.seen_order.push_back(key);
        if self.seen_order.len() > self.capacity {
            if let Some(stale) = self.seen_order.pop_front() {
                self.seen.remove(&stale);
            }
        }
    }
}
