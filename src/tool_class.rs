//! Shared fail-closed tool scheduling classification helpers (`CS-34`, `CS-85`).

#![cfg(any(feature = "advisor", feature = "vibe"))]

use std::collections::BTreeMap;

use oms_contracts::{CapabilitySpec, SchedulingClass, ToolDescriptor, ToolInvocation};

const fn scheduling_class_rank(class: SchedulingClass) -> u8 {
    match class {
        SchedulingClass::Read => 0,
        SchedulingClass::Write => 1,
        SchedulingClass::Exec => 2,
    }
}

/// Return the stricter (higher-risk) of two [`SchedulingClass`] values.
pub(crate) const fn max_scheduling_class(
    left: SchedulingClass,
    right: SchedulingClass,
) -> SchedulingClass {
    if scheduling_class_rank(left) >= scheduling_class_rank(right) {
        left
    } else {
        right
    }
}

/// Derive the worst-case [`SchedulingClass`] implied by a [`CapabilitySpec`], recursing into
/// delegated capability sets and failing closed as [`SchedulingClass::Exec`] on empty delegation.
pub(crate) fn capability_scheduling_class(root: &CapabilitySpec) -> SchedulingClass {
    let mut class = SchedulingClass::Read;
    let mut pending = vec![root];
    while let Some(capability) = pending.pop() {
        match capability {
            CapabilitySpec::FsRead { .. }
            | CapabilitySpec::SessionRead { .. }
            | CapabilitySpec::ArtifactRead { .. } => {}
            CapabilitySpec::FsWrite { .. } | CapabilitySpec::SessionAppend { .. } => {
                class = max_scheduling_class(class, SchedulingClass::Write);
            }
            CapabilitySpec::ProcessSpawn { .. }
            | CapabilitySpec::NetworkConnect { .. }
            | CapabilitySpec::SecretUse { .. } => {
                return SchedulingClass::Exec;
            }
            CapabilitySpec::Delegate { delegatable, .. } => {
                if delegatable.is_empty() {
                    return SchedulingClass::Exec;
                }
                pending.extend(delegatable);
            }
        }
    }
    class
}

/// Returns `true` if `capability` (or any delegated child) grants direct workspace mutation,
/// process execution, network access, or secret access.
#[cfg(feature = "vibe")]
pub(crate) fn capability_grants_direct_mutation_or_exec(root: &CapabilitySpec) -> bool {
    let mut pending = vec![root];
    while let Some(capability) = pending.pop() {
        match capability {
            CapabilitySpec::FsRead { .. }
            | CapabilitySpec::SessionRead { .. }
            | CapabilitySpec::SessionAppend { .. }
            | CapabilitySpec::ArtifactRead { .. } => {}
            CapabilitySpec::FsWrite { .. }
            | CapabilitySpec::ProcessSpawn { .. }
            | CapabilitySpec::NetworkConnect { .. }
            | CapabilitySpec::SecretUse { .. } => {
                return true;
            }
            CapabilitySpec::Delegate { delegatable, .. } => {
                if delegatable.is_empty() {
                    return true;
                }
                pending.extend(delegatable);
            }
        }
    }
    false
}

/// Classify a [`ToolInvocation`] fail-closed using registered `tool_classes` and granted
/// capabilities.
///
/// Unrecognized tools with empty `granted_capabilities` fail closed as [`SchedulingClass::Exec`];
/// granted mutating or external-effect capabilities always upgrade even known read-only names.
pub(crate) fn classify_tool_invocation(
    tool_classes: &BTreeMap<String, SchedulingClass>,
    invocation: &ToolInvocation,
) -> SchedulingClass {
    let mut class = if let Some(&registered) = tool_classes.get(&invocation.tool_id) {
        registered
    } else if invocation.granted_capabilities.is_empty() {
        SchedulingClass::Exec
    } else {
        SchedulingClass::Read
    };

    for capability in &invocation.granted_capabilities {
        class = max_scheduling_class(class, capability_scheduling_class(capability));
    }
    class
}

/// Derive the effective [`SchedulingClass`] of a [`ToolDescriptor`].
pub(crate) fn effective_descriptor_class(descriptor: &ToolDescriptor) -> SchedulingClass {
    let mut effective = descriptor.scheduling_class;
    for capability in &descriptor.required_capabilities {
        effective = max_scheduling_class(effective, capability_scheduling_class(capability));
    }
    effective
}

/// Build the default well-known tool scheduling classification table.
pub(crate) fn default_tool_classes() -> BTreeMap<String, SchedulingClass> {
    let mut map = BTreeMap::new();
    for read_tool in [
        "read_file",
        "list_dir",
        "grep",
        "find",
        "search",
        "glob",
        "read",
        "inspect",
        "stat",
        "git_status",
        "git_diff",
        "git_log",
    ] {
        map.insert(read_tool.to_owned(), SchedulingClass::Read);
    }
    for write_tool in [
        "write_file",
        "edit_file",
        "patch_file",
        "delete_file",
        "write",
        "edit",
        "apply_patch",
        "git_commit",
        "git_stage",
    ] {
        map.insert(write_tool.to_owned(), SchedulingClass::Write);
    }
    for exec_tool in [
        "shell",
        "bash",
        "exec",
        "run_command",
        "eval",
        "ssh",
        "fetch",
    ] {
        map.insert(exec_tool.to_owned(), SchedulingClass::Exec);
    }
    map
}
