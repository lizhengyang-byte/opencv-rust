# OpenCV → Rust Reimplementation · Document System (P-Series)

This directory is the project's **single source of truth** for planning, architecture, and
progress, organized with numbered `P0..P7` documents.

## Numbering scheme

| Scope | Type | Notes |
|---|---|---|
| `P0` Overview | Static | Goals / scope / strategy; updated only after frozen decisions change |
| `P1..P3` Topic specs | Static | Acceptance, modules, architecture; changes require an ADR in `P5` first |
| `P4` Milestones & progress | **Living** | Status is updated after every increment |
| `P5` Decision log (ADR) | **Living** | One entry appended per decision |
| `P6` Risk register | **Living** | Risk status reviewed periodically |
| `P7` Task backlog | **Living** | Tasks are broken down and checked off |

## Document index

| ID | File | Contents |
|---|---|---|
| P0 | `P0-overview.md` | Goals / scope / strategy / roadmap |
| P1 | `P1-acceptance-and-verification.md` | Tolerance standards / golden tests / test layers |
| P2 | `P2-module-list-and-priority.md` | Full 15-module table / dependencies / priorities / three tracks |
| P3 | `P3-architecture.md` | `Mat` / SIMD / parallelism / error handling / engineering rules |
| P4 | `P4-milestones-and-progress.md` | Milestones + progress status table |
| P5 | `P5-decision-log.md` | ADR decision records |
| P6 | `P6-risk-register.md` | Risks and mitigations |
| P7 | `P7-task-backlog.md` | Executable task list |

## Usage and update rules

1. **"How to do it" → read P3; "what to do / how far along" → read P4 / P7.**
2. Spec changes: record an ADR in P5 first, then edit the relevant static document.
3. After every increment (a task or milestone completed): update the P4 status table and
   check off the item in P7.
4. New module / feature: register it in P2 first, then add it to the P7 backlog.
