# P5 · Decision Log (ADR, living document)

## Decided

| ID | Date | Decision | Outcome | Status |
|---|---|---|---|---|
| D-001 | 2026-12-20 | Numerical acceptance | Agreement within tolerance (integers bit-exact; floats relative 1e-5 / absolute 1e-6) | Adopted |
| D-002 | 2026-12-20 | Scope | All `main` modules (15 modules) | Adopted |
| D-003 | 2026-12-20 | Dependency strategy | Everything self-built (codecs / video / GUI) | Adopted |
| D-004 | 2026-12-20 | Performance | SIMD parity required (abstraction layer) | Adopted |
| D-005 | 2026-12-20 | OpenCV version anchor | 4.10.0 | Adopted |
| D-006 | 2026-12-20 | Rust toolchain | nightly + `portable_simd` | Adopted |
| D-008 | 2026-12-20 | Project path | Relocated to pure-ASCII `C:\Users\30353\opencv-rust` (GNU ld can't handle CJK paths) | Adopted |
| D-009 | 2026-12-20 | `Mat` memory model | `Mat` = header (`rows`/`cols`/`mat_type`/`step`/`data_offset`) + `Arc<Vec<u8>>` full allocation; ROI views share the `Arc` and differ only in `rows`/`cols`/`data_offset`. Supersedes the `Arc<MatBuffer>` sketch in P3 §2. | Adopted |

## Pending

| ID | Question | Default suggestion | Blocking? |
|---|---|---|---|
| D-007 | Crate naming / directory details | `opencv-core`… | Low impact, adopt default |

## Decision rules

- Each decision: ID + date + background + outcome + impact.
- Changing an adopted decision: append a new entry marked "supersedes D-xxx"; never rewrite
  history.
