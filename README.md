# oms-middleware-advanced

Standalone opt-in advanced Slot 5 middlewares and orchestration modes for [OMS](https://github.com/Oh-My-Soup/oms-next).

## Modules & Cargo Features

Every subsystem is cleanly isolated in its own module and optional Cargo feature (all four are enabled by default in this opt-in crate):

| Module / Feature | Primary Types | Purpose |
| --- | --- | --- |
| `auto_thinking` | `AutoThinkingClassifier`, `LlmEffortClassifier`, `TurnComplexityInput`, `EffortDecision` | Evaluates prompt/turn complexity signals (code size, multi-file scope, debugging/architecture/security keywords, tool failure retries) to map `EffortPolicy::Auto` onto concrete `ThinkingEffort` (`Low`, `Medium`, `High`, `Max`) using deterministic offline rules plus an optional pluggable LLM judge, clamped to the active model's supported effort ladder. |
| `advisor` | `AdvisorMiddleware`, `WatchdogConfig`, `AdviseTool`, `AdvisorEmissionGuard`, `AdvisorReviewer` | Orchestrates a second-model turn review hook driven by `WATCHDOG.yml`, enforcing bounded session/run/per-advisor invocation budgets, anti-flood emission filtering, structured critique/approval verdicts (`Approve`, `Advise`, `RequestChanges`, `Block`), mutation gating on active blockers, and `/advisor` + `--advisor` controls. |
| `autolearn` | `AutolearnManager`, `LearnTool`, `ManageSkillTool`, `AutolearnController`, `LessonStore` | Authors, validates, lists, updates, deletes, and prunes learned Markdown skills (`<name>/SKILL.md`) strictly confined inside an isolated `managed-skills/` directory backed by `oms-platform-fs-safe::SafeDir`. |
| `vibe` | `VibeDirector`, `AgentMode::Vibe`, `VibeWorkerMesh`, `VibeAssignTool`, `VibeStatusTool`, `VibeReviewTool` | Read-only director mode enforcing read-only tool restrictions on the director while orchestrating persistent worker sessions (`vibe_assign`, `vibe_status`, `vibe_review`, `/vibe`) over traits compatible with `oms-mesh`. |

## RFC-0001 Security Model

- **Zero `unsafe` (`#![forbid(unsafe_code)]`)**: Enforced across the entire crate (`CS-15`, `CS-64`), pure Rust dependencies only.
- **Confined Filesystem Boundaries (`R13`, `CS-85`)**:
  - `AutolearnManager` opens `managed-skills/` exclusively via `oms-platform-fs-safe::SafeDir` (`openat2(RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS)` on Linux, `openat(O_NOFOLLOW)` on macOS, `NtCreateFile(FILE_OPEN_REPARSE_POINT)` on Windows).
  - Rejects symlinked roots, symlinked skill directories, symlinked `SKILL.md` entries, `..`/slash/backslash/NUL escapes, Windows reserved filenames, non-`SKILL.md` targets, executable permission bits on Unix, binary magic headers (`ELF`, `MZ`, Mach-O, Wasm, ZIP), shebang (`#!`) scripts, HTML `<script>` / `javascript:` payloads, prompt-boundary escape tags (`</skills>`, `<system-directive>`), and pipe-to-shell execution cradles (`R13`).
  - `WatchdogConfig::load_from_safe_dir` and `discover_in_safe_dir` load `WATCHDOG.yml` strictly through `SafeDir` with bounded byte caps and duplicate-key rejection. The `WATCHDOG.yml` of a project can only lower limits, remove tools and disable advisors of the user.
- **Fail-Closed Director & Tool Gating (`CS-34`)**:
  - `VibeDirector` hard-denies all direct `Write`, `Exec`, and unregistered tools while in `AgentMode::Vibe`, and even inspects `granted_capabilities` on `vibe_assign` / `vibe_status` / `vibe_review` so spoofed or amplified capability grants (`FsWrite`, `ProcessSpawn`, `NetworkConnect`, `SecretUse`, or empty `Delegate`) are rejected fail-closed.
- **Bounded Resources & Checked Arithmetic (`CS-36`, `CS-37`)**:
  - Explicit bounds cap prompt scan bytes, YAML document bytes/depth/nodes, advisor roster size, per-session/per-run/per-advisor invocation counts, per-update note budgets, managed skill byte/count/provenance limits, and Vibe worker/assignment/lifecycle budgets.
- **Secret Redaction (`CS-54`, `CS-56`, `R19`)**:
  - `redact_sensitive_text` scrubs bearer tokens, provider API keys, and credential assignments from `Debug` formatters, error messages, and verdicts; YAML parse errors never echo raw source lines.

## Development

Requires Rust `1.100.1` with `oms-contracts` and `oms-platform` checked out next to this repository.

```bash
cargo test --all-features
cargo clippy --workspace --all-targets --all-features -- --deny warnings
```

## License

[MIT](LICENSE)
