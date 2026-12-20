# P6 · Risk Register (living document)

| # | Risk | Probability | Impact | Mitigation | Status |
|---|---|---|---|---|---|
| R-001 | Effort underestimated, no visible results for long stretches | High | High | Rolling milestone delivery; each phase verifiable | Monitoring |
| R-002 | SIMD parity complicates algorithm code | Medium | Medium | Abstraction-layer isolation; scalar-first | Monitoring |
| R-003 | `Mat` memory model conflicts with Rust ownership | Medium | Medium | `Arc` sharing + controlled `unsafe` | Monitoring |
| R-004 | `dnn` / codec scope explodes | Medium | High | Independent track, tackled last, scope can be trimmed | Monitoring |
| R-005 | Floating-point tail-bit drift vs C++ | Medium | Low | Covered by tolerance acceptance | Monitoring |
| R-006 | Fully self-built codecs take too long | High | Medium | Three parallel tracks, don't block core | Monitoring |

Status legend: Monitoring / Mitigating / Mitigated / Closed

## Update rules

- New risk: append a row with a unique ID.
- At each milestone retrospective, update each row's status and probability/impact.
