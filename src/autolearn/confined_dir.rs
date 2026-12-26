//! Confined ancestor validation and directory creation helpers for `autolearn` (`CS-45`, `CS-85`).

use std::{
    io,
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use oms_platform_fs_safe::{FsSafeError, SafeDir, is_reserved_metadata_component};

use crate::{error::AdvancedMiddlewareError, redaction::redact_sensitive_text};

static INIT_MARKER_SEQ: AtomicU64 = AtomicU64::new(1);

enum AncestorResolution {
    ExistingDir(PathBuf),
    Missing,
}

/// Canonical macOS root compatibility symlinks (`/tmp -> private/tmp`, `/var -> private/var`,
/// `/etc -> private/etc`) resolved to real directories before opening a [`SafeDir`] with
/// `O_NOFOLLOW` (`CS-45`).
fn macos_root_aliases() -> [(&'static Path, &'static Path); 3] {
    [
        (Path::new("/tmp"), Path::new("/private/tmp")),
        (Path::new("/var"), Path::new("/private/var")),
        (Path::new("/etc"), Path::new("/private/etc")),
    ]
}

fn resolve_existing_ancestor(
    candidate: &Path,
    aliases: &[(&Path, &Path)],
) -> Result<AncestorResolution, AdvancedMiddlewareError> {
    let resolved = if let Some(&(_, alias_target)) = aliases
        .iter()
        .find(|&&(alias_link, _)| candidate == alias_link)
    {
        match std::fs::symlink_metadata(candidate) {
            Ok(meta) if meta.file_type().is_symlink() => alias_target,
            _ => candidate,
        }
    } else {
        candidate
    };

    match std::fs::symlink_metadata(resolved) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(AdvancedMiddlewareError::PathConfinedViolation {
                    target: redact_sensitive_text(&resolved.display().to_string()),
                    reason: "managed-skills directory path traverses a symlink".to_owned(),
                });
            }
            if !meta.is_dir() {
                return Err(AdvancedMiddlewareError::PathConfinedViolation {
                    target: redact_sensitive_text(&resolved.display().to_string()),
                    reason: "managed-skills ancestor component is not a directory".to_owned(),
                });
            }
            Ok(AncestorResolution::ExistingDir(resolved.to_path_buf()))
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(AncestorResolution::Missing),
        Err(err) => Err(AdvancedMiddlewareError::FsSafe(format!(
            "failed inspecting ancestor directory: {err}"
        ))),
    }
}

/// Verify no existing ancestor component of `target` traverses a symlink or non-directory,
/// resolving macOS `/tmp`, `/var`, `/etc` compatibility links to `/private/{tmp,var,etc}`.
pub(crate) fn ensure_no_symlink_ancestors(target: &Path) -> Result<(), AdvancedMiddlewareError> {
    let macos_aliases = macos_root_aliases();
    let aliases: &[(&Path, &Path)] = if cfg!(target_os = "macos") {
        &macos_aliases
    } else {
        &[]
    };
    ensure_no_symlink_ancestors_with_aliases(target, aliases)
}

fn ensure_no_symlink_ancestors_with_aliases(
    target: &Path,
    aliases: &[(&Path, &Path)],
) -> Result<(), AdvancedMiddlewareError> {
    if target.as_os_str().is_empty() {
        return Err(AdvancedMiddlewareError::PathConfinedViolation {
            target: String::new(),
            reason: "managed-skills directory path must not be empty".to_owned(),
        });
    }

    let mut prefix = PathBuf::new();
    for component in target.components() {
        match component {
            Component::ParentDir => {
                return Err(AdvancedMiddlewareError::PathConfinedViolation {
                    target: redact_sensitive_text(&target.display().to_string()),
                    reason: "managed-skills directory path must not contain `..`".to_owned(),
                });
            }
            Component::CurDir => continue,
            Component::Prefix(_) | Component::RootDir => {
                prefix.push(component.as_os_str());
                continue;
            }
            Component::Normal(segment) => {
                prefix.push(segment);
            }
        }

        match resolve_existing_ancestor(&prefix, aliases)? {
            AncestorResolution::ExistingDir(resolved) => prefix = resolved,
            AncestorResolution::Missing => break,
        }
    }
    Ok(())
}

/// Create any missing trailing directory components of `target` strictly beneath an open
/// [`SafeDir`] handle, resolving macOS `/tmp`, `/var`, `/etc` root symlinks to `/private/...`
/// before calling [`SafeDir::open`].
pub(crate) fn create_missing_dir_confined(target: &Path) -> Result<(), AdvancedMiddlewareError> {
    let macos_aliases = macos_root_aliases();
    let aliases: &[(&Path, &Path)] = if cfg!(target_os = "macos") {
        &macos_aliases
    } else {
        &[]
    };
    create_missing_dir_confined_with_aliases(target, aliases)
}

fn create_missing_dir_confined_with_aliases(
    target: &Path,
    aliases: &[(&Path, &Path)],
) -> Result<(), AdvancedMiddlewareError> {
    let mut existing_base = PathBuf::new();
    let mut missing: Vec<String> = Vec::new();
    let mut in_missing = false;

    for component in target.components() {
        match component {
            Component::ParentDir => {
                return Err(AdvancedMiddlewareError::PathConfinedViolation {
                    target: redact_sensitive_text(&target.display().to_string()),
                    reason: "managed-skills directory path must not contain `..`".to_owned(),
                });
            }
            Component::CurDir => {}
            Component::Prefix(_) | Component::RootDir => {
                existing_base.push(component.as_os_str());
            }
            Component::Normal(segment) => {
                if !in_missing {
                    let candidate = existing_base.join(segment);
                    match resolve_existing_ancestor(&candidate, aliases)? {
                        AncestorResolution::ExistingDir(resolved) => {
                            existing_base = resolved;
                            continue;
                        }
                        AncestorResolution::Missing => {
                            in_missing = true;
                        }
                    }
                }

                let name = segment.to_str().ok_or_else(|| {
                    AdvancedMiddlewareError::PathConfinedViolation {
                        target: redact_sensitive_text(&target.display().to_string()),
                        reason: "managed-skills directory component must be valid UTF-8".to_owned(),
                    }
                })?;
                if is_reserved_metadata_component(name) {
                    return Err(AdvancedMiddlewareError::PathConfinedViolation {
                        target: redact_sensitive_text(&target.display().to_string()),
                        reason: format!(
                            "refusing to auto-create reserved metadata directory `{name}`"
                        ),
                    });
                }
                missing.push(name.to_owned());
            }
        }
    }

    if missing.is_empty() {
        return Ok(());
    }

    let base_path = if existing_base.as_os_str().is_empty() {
        Path::new(".")
    } else {
        existing_base.as_path()
    };
    let base_safe = SafeDir::open(base_path)?;
    let seq = INIT_MARKER_SEQ.fetch_add(1, Ordering::Relaxed);
    let marker = format!(".autolearn_dir_init_{}_{seq}", std::process::id());
    let rel_marker = format!("{}/{marker}", missing.join("/"));
    base_safe.write_file_atomic(&rel_marker, b"", true, false)?;
    match base_safe.remove_file(&rel_marker) {
        Ok(()) | Err(FsSafeError::NotFound { .. }) => Ok(()),
        Err(err) => Err(err.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macos_system_root_aliases_map_tmp_var_and_etc_under_private() {
        let aliases = macos_root_aliases();
        assert_eq!(
            aliases,
            [
                (Path::new("/tmp"), Path::new("/private/tmp")),
                (Path::new("/var"), Path::new("/private/var")),
                (Path::new("/etc"), Path::new("/private/etc")),
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn create_missing_dir_confined_resolves_system_root_symlink_before_opening_safe_dir() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(tmp.path()).unwrap();
        let private_tmp = root.join("private").join("tmp");
        std::fs::create_dir_all(&private_tmp).unwrap();

        let alias_tmp = root.join("tmp");
        symlink(&private_tmp, &alias_tmp).unwrap();

        // Confirm opening the symlinked parent directly fails with SymlinkBlocked (mirrors macOS
        // O_NOFOLLOW on `/tmp -> private/tmp`).
        assert!(matches!(
            SafeDir::open(&alias_tmp),
            Err(FsSafeError::SymlinkBlocked { .. })
        ));

        let aliases = [(alias_tmp.as_path(), private_tmp.as_path())];
        let direct_child = alias_tmp.join("managed-skills");
        ensure_no_symlink_ancestors_with_aliases(&direct_child, &aliases).unwrap();
        create_missing_dir_confined_with_aliases(&direct_child, &aliases).unwrap();
        ensure_no_symlink_ancestors_with_aliases(&direct_child, &aliases).unwrap();
        assert!(private_tmp.join("managed-skills").is_dir());

        let opened = SafeDir::open(&direct_child).unwrap();
        assert_eq!(opened.list_dir_bounded("", 8).unwrap().len(), 0);
        drop(opened);

        // Nested missing child beneath the resolved system root symlink also creates cleanly.
        let nested_child = alias_tmp.join("nested-parent").join("managed-skills");
        create_missing_dir_confined_with_aliases(&nested_child, &aliases).unwrap();
        assert!(private_tmp.join("nested-parent/managed-skills").is_dir());

        // Simulated `/var` and `/etc` system root symlinks also resolve before `SafeDir::open`.
        for name in ["var", "etc"] {
            let private_dir = root.join("private").join(name);
            std::fs::create_dir_all(&private_dir).unwrap();
            let alias_dir = root.join(name);
            symlink(&private_dir, &alias_dir).unwrap();
            let dir_aliases = [(alias_dir.as_path(), private_dir.as_path())];
            let child = alias_dir.join("managed-skills");
            ensure_no_symlink_ancestors_with_aliases(&child, &dir_aliases).unwrap();
            create_missing_dir_confined_with_aliases(&child, &dir_aliases).unwrap();
            assert!(private_dir.join("managed-skills").is_dir());
        }

        // Non-system symlinks inside the resolved private directory remain blocked fail-closed.
        let outside = root.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        let child_link = private_tmp.join("sneaky-link");
        symlink(&outside, &child_link).unwrap();
        let escaped_target = alias_tmp.join("sneaky-link").join("managed-skills");
        assert!(matches!(
            create_missing_dir_confined_with_aliases(&escaped_target, &aliases),
            Err(AdvancedMiddlewareError::PathConfinedViolation { .. })
        ));
        assert!(!outside.join("managed-skills").exists());
    }
}
