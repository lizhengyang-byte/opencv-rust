# P1 · Acceptance & Verification System

## 1. Numerical acceptance criteria (D-001)

| Data type | Acceptance criterion |
|---|---|
| Integers (8U/8S/16U/16S/32S) | **Bit-exact** equality with the C++ output |
| Floats (32F/64F) | Relative tolerance `1e-5` **and** absolute tolerance `1e-6` |
| Special functions (keypoints / contours / corners) | Semantic tolerance (e.g. keypoint coordinates `1e-3`, response values `1e-4`) |

> Tolerances absorb tail-bit drift from C++ compiler optimizations, FMA, and SIMD ordering —
> these are expected and acceptable differences.

## 2. Golden test mechanism

```
test spec (JSON) ──┬──► C++ oracle generator (compiled official OpenCV) ──► golden output files (committed)
                   └──► Rust implementation ───────────────────────────────► comparison (relative + absolute tolerance)
```

- **The spec is the single source of truth**: `tests/specs/*.json` declares
  `{module, function, parameters, input path}` and is shared by both the C++ and Rust sides.
- **Golden files are committed**: Rust tests compare only against in-repo golden files and do
  **not** depend on a C++ runtime, so CI is self-contained.
- **Oracle generator**: `tools/oracle_gen/` (C++, linked against official OpenCV), run once
  locally or in CI; its output is committed.

## 3. Test layers

| Layer | Contents | Trigger |
|---|---|---|
| Unit tests | Correctness of a single function / type | Every commit |
| Integration tests | Multi-function collaboration within a module | Every commit |
| Golden | Tolerance comparison against C++ output | Every commit + full regression |
| Differential fuzz | Random-input dual comparison | Periodically / before milestones |
| API diff | tree-sitter extraction of the public API list, diffed | At module completion |

## 4. Test data

- Corpus: `opencv_extra/testdata` (official) + synthesized random matrices (fixed seed for
  reproducibility).

## 5. Acceptance gate (DoD)

A feature is "done" = implementation + corresponding golden pass + unit tests + green
`clippy` / `fmt`.
